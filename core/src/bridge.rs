//! Minimal client for Looking Glass Bridge, which listens on this machine only.
//! Bridge answers HTTP PUT requests with JSON whose fields are wrapped as
//! `{"name": ..., "type": ..., "value": ...}`.

use serde_json::{json, Map, Value};
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::time::{Duration, Instant};

const HOST: &str = "127.0.0.1:33334";
const SESSION: &str = "hologramStage";
const PLAYLIST: &str = "hologramStage";
/// Bridge replies are small; anything larger is not a reply we understand.
const MAX_REPLY: usize = 4 * 1024 * 1024;
/// Longest a whole exchange may take, however slowly the bytes arrive.
const DEADLINE: Duration = Duration::from_secs(20);

fn find(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack.windows(needle.len()).position(|w| w == needle)
}

/// HTTP status code and body, once the whole reply has arrived. `closed` means the peer hung up,
/// which ends a body that declares neither a length nor chunking.
fn parse_reply(raw: &[u8], closed: bool) -> Option<Result<(u16, Vec<u8>), String>> {
    let split = find(raw, b"\r\n\r\n")?;
    let head = String::from_utf8_lossy(&raw[..split]).to_ascii_lowercase();
    let body = &raw[split + 4..];
    let Some(code) = head.split_whitespace().nth(1).and_then(|c| c.parse::<u16>().ok()) else {
        return Some(Err("Bridge sent a malformed HTTP status line".into()));
    };
    let header = |name: &str| head.lines().find_map(|l| l.strip_prefix(name)).map(str::trim);
    let body = if header("transfer-encoding:").is_some_and(|v| v.contains("chunked")) {
        match dechunk(body)? {
            Ok(body) => body,
            Err(e) => return Some(Err(e)),
        }
    } else if let Some(length) = header("content-length:").and_then(|v| v.parse::<usize>().ok()) {
        if body.len() < length {
            return None;
        }
        body[..length].to_vec()
    } else if closed {
        body.to_vec()
    } else {
        return None;
    };
    Some(Ok((code, body)))
}

fn dechunk(mut body: &[u8]) -> Option<Result<Vec<u8>, String>> {
    let mut out = Vec::new();
    loop {
        let line_end = find(body, b"\r\n")?;
        let size_text = String::from_utf8_lossy(&body[..line_end]);
        let size = match usize::from_str_radix(size_text.split(';').next().unwrap_or("").trim(), 16) {
            Ok(size) if size <= MAX_REPLY => size,
            _ => return Some(Err("malformed chunk from Bridge".into())),
        };
        body = &body[line_end + 2..];
        if size == 0 {
            return Some(Ok(out));
        }
        if body.len() < size + 2 {
            return None;
        }
        out.extend_from_slice(&body[..size]);
        body = &body[size + 2..];
    }
}

/// Sends one request. Endpoints are fixed identifiers, never user text.
pub fn put(endpoint: &str, body: &Value) -> Result<Value, String> {
    if endpoint.is_empty() || !endpoint.bytes().all(|b| b.is_ascii_lowercase() || b == b'_') {
        return Err(format!("invalid Bridge endpoint {endpoint:?}"));
    }
    let addr: SocketAddr = HOST.parse().map_err(|e| format!("bad Bridge address: {e}"))?;
    let unreachable = |e: std::io::Error| format!("Looking Glass Bridge is not answering on {HOST}: {e}");
    let started = Instant::now();
    let mut stream = TcpStream::connect_timeout(&addr, Duration::from_secs(2)).map_err(unreachable)?;
    stream.set_read_timeout(Some(Duration::from_secs(5))).map_err(unreachable)?;
    stream.set_write_timeout(Some(Duration::from_secs(5))).map_err(unreachable)?;
    let payload = body.to_string();
    let request = format!(
        "PUT /{endpoint} HTTP/1.1\r\nHost: {HOST}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}",
        payload.len()
    );
    stream.write_all(request.as_bytes()).map_err(unreachable)?;

    let mut raw = Vec::new();
    let mut chunk = [0u8; 8192];
    let (code, body) = loop {
        let n = stream.read(&mut chunk).map_err(|e| format!("Bridge stopped answering {endpoint}: {e}"))?;
        raw.extend_from_slice(&chunk[..n]);
        if let Some(reply) = parse_reply(&raw, n == 0) {
            break reply?;
        }
        if n == 0 {
            return Err(format!("Bridge closed the connection during {endpoint}"));
        }
        if raw.len() > MAX_REPLY || started.elapsed() > DEADLINE {
            return Err(format!("Bridge reply to {endpoint} is too large or too slow"));
        }
    };
    if !(200..300).contains(&code) {
        return Err(format!("Bridge answered {endpoint} with HTTP {code}"));
    }
    let reply: Value = serde_json::from_slice(&body).map_err(|e| format!("Bridge sent unreadable JSON for {endpoint}: {e}"))?;
    match unwrap(&reply["status"]).as_str() {
        Some("Completion") => Ok(reply),
        Some(other) => Err(format!("Bridge refused {endpoint}: {other}")),
        None => Err(format!("Bridge gave no status for {endpoint}")),
    }
}

/// Strips Bridge's `{"name", "type", "value"}` wrapper from a field.
fn unwrap(field: &Value) -> &Value {
    match field {
        Value::Object(map) if map.contains_key("value") => &map["value"],
        other => other,
    }
}

/// Parses a field whose value is JSON carried inside a string; empty strings become null.
fn embedded(field: &Value) -> Value {
    unwrap(field).as_str().and_then(|s| serde_json::from_str(s).ok()).unwrap_or(Value::Null)
}

struct Session(String);

impl Session {
    fn open() -> Result<Self, String> {
        let reply = put("enter_orchestration", &json!({ "name": SESSION }))?;
        match unwrap(&reply["payload"]).as_str() {
            Some(token) if !token.is_empty() => Ok(Session(token.to_string())),
            _ => Err("Bridge did not return an orchestration token".into()),
        }
    }

    fn call(&self, endpoint: &str, mut body: Map<String, Value>) -> Result<Value, String> {
        body.insert("orchestration".into(), Value::String(self.0.clone()));
        put(endpoint, &Value::Object(body))
    }
}

/// Every display Bridge sees. Looking Glass devices carry a calibration; ordinary monitors do not.
pub fn status() -> Result<Value, String> {
    let session = Session::open()?;
    let reply = session.call("available_output_devices", Map::new());
    // A read-only query has no reason to keep its session; a cast keeps its own so playback continues.
    let _ = session.call("exit_orchestration", Map::new());
    let mut devices = Vec::new();
    if let Value::Object(entries) = unwrap(&reply?["payload"]) {
        for device in entries.values().map(unwrap).filter(|d| d.is_object()) {
            devices.push(json!({
                "hwid": unwrap(&device["hwid"]),
                "hardwareVersion": unwrap(&device["hardwareVersion"]),
                "calibration": embedded(&device["calibration"]),
                "defaultQuilt": embedded(&device["defaultQuilt"]),
            }));
        }
    }
    Ok(json!({ "devices": devices }))
}

/// Shows a quilt image on the Looking Glass by playing it as a one-item playlist.
pub fn cast(path: &str, cols: u32, rows: u32, aspect: f64, views: u32) -> Result<Value, String> {
    if !std::path::Path::new(path).is_file() {
        return Err(format!("quilt file not found: {path}"));
    }
    let session = Session::open()?;
    let named = |extra: Value| -> Map<String, Value> {
        let mut body = extra.as_object().cloned().unwrap_or_default();
        body.insert("name".into(), Value::String(PLAYLIST.into()));
        body
    };
    // Clearing a playlist that does not exist yet is expected to fail on the first cast.
    let _ = session.call("delete_playlist", named(json!({})));
    session.call("instance_playlist", named(json!({ "loop": "true" })))?;
    session.call(
        "insert_playlist_entry",
        named(json!({
            "id": -1, "index": 0, "uri": path, "rows": rows, "cols": cols, "aspect": aspect,
            "view_count": views, "isRGBD": 0, "focus": 0.0, "zoom": 1.0, "crop_pos_x": 0.0, "crop_pos_y": 0.0,
        })),
    )?;
    session.call("play_playlist", named(json!({ "head_index": -1 })))?;
    Ok(json!({ "playing": path }))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn body(raw: &[u8], closed: bool) -> Option<Result<(u16, Vec<u8>), String>> {
        parse_reply(raw, closed)
    }

    #[test]
    fn reads_bodies_framed_by_length_chunks_or_close() {
        let plain = b"HTTP/1.1 200 OK\r\nContent-Length: 4\r\n\r\n{}  extra";
        assert_eq!(body(plain, false).unwrap().unwrap(), (200, b"{}  ".to_vec()));
        assert!(body(b"HTTP/1.1 200 OK\r\nContent-Length: 9\r\n\r\n{}", false).is_none());
        let chunked = b"HTTP/1.1 200 OK\r\nTransfer-Encoding:chunked\r\n\r\n2\r\n{\"\r\n3\r\na\":\r\n2\r\n1}\r\n0\r\n\r\n";
        assert_eq!(body(chunked, false).unwrap().unwrap().1, b"{\"a\":1}");
        assert!(body(&chunked[..chunked.len() - 8], false).is_none());
        let unframed = b"HTTP/1.1 200 OK\r\nServer: x\r\n\r\n{\"a\":1}";
        assert!(body(unframed, false).is_none());
        assert_eq!(body(unframed, true).unwrap().unwrap().1, b"{\"a\":1}");
    }

    #[test]
    fn reports_status_codes_and_refuses_hostile_framing() {
        let failed = b"HTTP/1.1 500 Internal Server Error\r\nContent-Length: 2\r\n\r\n{}";
        assert_eq!(body(failed, false).unwrap().unwrap().0, 500);
        assert!(body(b"garbage\r\n\r\n", true).unwrap().is_err());
        let huge = b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\nffffffffffffffff\r\n";
        assert!(body(huge, false).unwrap().is_err());
    }

    #[test]
    fn unwraps_typed_fields_and_embedded_json() {
        let field = json!({ "name": "hwid", "type": "WSTRING", "value": "LKG-1" });
        assert_eq!(unwrap(&field), "LKG-1");
        let quilt = json!({ "name": "defaultQuilt", "type": "WSTRING", "value": "{\"tileX\": 11}" });
        assert_eq!(embedded(&quilt)["tileX"], 11);
        assert!(embedded(&json!({ "value": "" })).is_null());
    }

    #[test]
    fn rejects_endpoints_that_are_not_identifiers() {
        assert!(put("bad endpoint\r\nX: y", &json!({})).is_err());
        assert!(put("", &json!({})).is_err());
    }
}
