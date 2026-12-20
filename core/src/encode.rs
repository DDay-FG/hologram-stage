//! Turns a folder of quilt frames into a quilt video by running ffmpeg as a child process.
//! The work is asynchronous: `start` returns a handle, `poll` reports progress, `cancel` stops it.
//! ffmpeg is found in fixed places and on PATH only, never from a project file, and is started
//! with an argument list, never through a shell.

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

/// Frame files are `quilt_00000.png`, `quilt_00001.png`, ... in playback order.
pub const FRAME_PATTERN: &str = "quilt_%05d.png";
const FIXED_DIRS: [&str; 3] = ["/opt/homebrew/bin", "/usr/local/bin", "/usr/bin"];
/// Encoders in order of preference. Software HEVC first: Looking Glass recommends HEVC for large quilts.
const ENCODERS: [(&str, &[&str]); 4] = [
    ("libx265", &["-preset", "fast", "-crf", "20", "-tag:v", "hvc1", "-x265-params", "log-level=error"]),
    ("hevc_videotoolbox", &["-q:v", "65", "-tag:v", "hvc1"]),
    ("libx264", &["-preset", "fast", "-crf", "18"]),
    ("h264_videotoolbox", &["-q:v", "65"]),
];

struct Job {
    child: Child,
    frames: Arc<AtomicU64>,
    part: PathBuf,
    out: PathBuf,
    log: PathBuf,
}

pub enum Poll {
    Running(u64),
    Done(PathBuf),
    Failed(String),
}

static JOBS: Mutex<Option<HashMap<u32, Job>>> = Mutex::new(None);
static NEXT_ID: AtomicU32 = AtomicU32::new(1);

fn jobs<T>(work: impl FnOnce(&mut HashMap<u32, Job>) -> T) -> T {
    let mut guard = JOBS.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    work(guard.get_or_insert_with(HashMap::new))
}

/// The ffmpeg executable, searched on PATH and then in the usual install folders.
pub fn ffmpeg() -> Result<PathBuf, String> {
    let on_path = std::env::var_os("PATH").map(|p| std::env::split_paths(&p).collect::<Vec<_>>()).unwrap_or_default();
    on_path
        .into_iter()
        .chain(FIXED_DIRS.iter().map(PathBuf::from))
        .filter(|dir| dir.is_absolute())
        .map(|dir| dir.join("ffmpeg"))
        .find(|candidate| candidate.is_file())
        .ok_or_else(|| "ffmpeg is not installed. Install it with: brew install ffmpeg".to_string())
}

fn pick_encoder(ffmpeg: &Path) -> Result<(&'static str, &'static [&'static str]), String> {
    let listing = Command::new(ffmpeg)
        .args(["-hide_banner", "-encoders"])
        .stdin(Stdio::null())
        .stderr(Stdio::null())
        .output()
        .map_err(|e| format!("cannot run {}: {e}", ffmpeg.display()))?;
    let text = String::from_utf8_lossy(&listing.stdout);
    choose(&text).ok_or_else(|| "this ffmpeg has no H.265 or H.264 encoder".to_string())
}

/// First preferred encoder that appears as a whole word in ffmpeg's encoder listing.
fn choose(listing: &str) -> Option<(&'static str, &'static [&'static str])> {
    ENCODERS.iter().copied().find(|(name, _)| listing.split_whitespace().any(|word| word == *name))
}

/// Arguments after the executable. `fps` is the playback rate of the frame files.
fn arguments(frames_dir: &Path, fps: f64, encoder: (&str, &[&str]), part: &Path) -> Vec<std::ffi::OsString> {
    let words = |values: &[&str]| values.iter().map(std::ffi::OsString::from).collect::<Vec<_>>();
    let mut args = words(&["-hide_banner", "-nostdin", "-y", "-loglevel", "error", "-nostats", "-progress", "pipe:1"]);
    args.extend(words(&["-framerate", &format!("{fps:.6}"), "-start_number", "0", "-i"]));
    args.push(frames_dir.join(FRAME_PATTERN).into_os_string());
    args.extend(words(&["-c:v", encoder.0]));
    args.extend(words(encoder.1));
    args.extend(words(&["-pix_fmt", "yuv420p", "-movflags", "+faststart", "-f", "mp4"]));
    args.push(part.as_os_str().to_owned());
    args
}

/// Starts encoding `frames_dir` into `out`. Returns a handle for `poll` and `cancel`.
pub fn start(frames_dir: &Path, fps: f64, out: &Path) -> Result<u32, String> {
    if !(fps.is_finite() && (1.0..=240.0).contains(&fps)) {
        return Err(format!("frame rate {fps} is outside 1 to 240"));
    }
    if !frames_dir.is_absolute() || !out.is_absolute() {
        return Err("encoding needs absolute paths".into());
    }
    if !frames_dir.join(FRAME_PATTERN.replace("%05d", "00000")).is_file() {
        return Err(format!("no quilt frames in {}", frames_dir.display()));
    }
    let ffmpeg = ffmpeg()?;
    let encoder = pick_encoder(&ffmpeg)?;
    let part = out.with_extension("part.mp4");
    let log = out.with_extension("ffmpeg.log");
    let log_file = File::create(&log).map_err(|e| format!("cannot write {}: {e}", log.display()))?;
    let mut child = Command::new(&ffmpeg)
        .args(arguments(frames_dir, fps, encoder, &part))
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::from(log_file))
        .spawn()
        .map_err(|e| format!("cannot start ffmpeg: {e}"))?;
    let frames = Arc::new(AtomicU64::new(0));
    if let Some(stdout) = child.stdout.take() {
        let counter = Arc::clone(&frames);
        // ffmpeg reports `frame=N` lines; the thread ends when ffmpeg closes its output.
        std::thread::spawn(move || {
            for line in BufReader::new(stdout).lines().map_while(Result::ok) {
                if let Some(count) = line.strip_prefix("frame=").and_then(|n| n.trim().parse::<u64>().ok()) {
                    counter.store(count, Ordering::Relaxed);
                }
            }
        });
    }
    let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
    jobs(|all| {
        all.insert(id, Job { child, frames, part, out: out.to_path_buf(), log });
    });
    Ok(id)
}

fn tail(log: &Path) -> String {
    let text = std::fs::read_to_string(log).unwrap_or_default();
    let lines: Vec<&str> = text.lines().filter(|l| !l.trim().is_empty()).collect();
    lines[lines.len().saturating_sub(3)..].join(" | ")
}

/// Reports progress. A finished or failed job is forgotten, so poll it once more only to learn that.
pub fn poll(id: u32) -> Result<Poll, String> {
    jobs(|all| {
        let job = all.get_mut(&id).ok_or_else(|| format!("no encode with handle {id}"))?;
        let status = match job.child.try_wait() {
            Ok(None) => return Ok(Poll::Running(job.frames.load(Ordering::Relaxed))),
            Ok(Some(status)) => Ok(status),
            Err(e) => Err(format!("lost track of ffmpeg: {e}")),
        };
        let job = all.remove(&id).expect("job was just found");
        let outcome = match status {
            Ok(status) if status.success() => std::fs::rename(&job.part, &job.out)
                .map(|_| Poll::Done(job.out.clone()))
                .unwrap_or_else(|e| Poll::Failed(format!("cannot move the video into place: {e}"))),
            Ok(status) => Poll::Failed(format!("ffmpeg stopped with {status}: {}", tail(&job.log))),
            Err(message) => Poll::Failed(message),
        };
        if matches!(outcome, Poll::Failed(_)) {
            let _ = std::fs::remove_file(&job.part);
        }
        if matches!(outcome, Poll::Done(_)) {
            let _ = std::fs::remove_file(&job.log);
        }
        Ok(outcome)
    })
}

/// Stops an encode and removes its unfinished file. Unknown handles are ignored.
pub fn cancel(id: u32) {
    if let Some(mut job) = jobs(|all| all.remove(&id)) {
        let _ = job.child.kill();
        let _ = job.child.wait();
        let _ = std::fs::remove_file(&job.part);
        let _ = std::fs::remove_file(&job.log);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quilt::write_png;

    #[test]
    fn prefers_software_hevc_and_matches_whole_names() {
        let listing = " V....D libx264rgb  x\n V....D h264_videotoolbox  y\n V....D hevc_videotoolbox z\n";
        assert_eq!(choose(listing).unwrap().0, "hevc_videotoolbox");
        assert_eq!(choose(" V..... libx264 a\n V..... libx265 b").unwrap().0, "libx265");
        assert!(choose(" V....D libx264rgb  x").is_none());
    }

    #[test]
    fn arguments_never_pass_through_a_shell() {
        let dir = Path::new("/tmp/a b; rm -rf $HOME");
        let args = arguments(dir, 24.0, ENCODERS[0], Path::new("/tmp/out.part.mp4"));
        let input = args.iter().position(|a| a == "-i").unwrap();
        assert_eq!(args[input + 1], dir.join(FRAME_PATTERN).into_os_string(), "the folder stays one argument");
        assert_eq!(args.last().unwrap(), "/tmp/out.part.mp4");
        assert!(args.iter().any(|a| a == "yuv420p"));
    }

    #[test]
    fn refuses_bad_requests_before_starting_anything() {
        let tmp = std::env::temp_dir();
        assert!(start(&tmp, 0.0, &tmp.join("x.mp4")).unwrap_err().contains("frame rate"));
        assert!(start(Path::new("relative"), 24.0, &tmp.join("x.mp4")).unwrap_err().contains("absolute"));
        let empty = tmp.join(format!("lkgcore_empty_{}", std::process::id()));
        std::fs::create_dir_all(&empty).unwrap();
        assert!(start(&empty, 24.0, &tmp.join("x.mp4")).unwrap_err().contains("no quilt frames"));
        std::fs::remove_dir_all(&empty).unwrap();
        assert!(poll(u32::MAX).is_err());
        cancel(u32::MAX);
    }

    /// Runs only where ffmpeg is installed: encodes three small frames and checks the file appears.
    #[test]
    fn encodes_frames_into_a_video() {
        if ffmpeg().is_err() {
            return;
        }
        let dir = std::env::temp_dir().join(format!("lkgcore_encode_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        for frame in 0..3u8 {
            write_png(&dir.join(format!("quilt_{frame:05}.png")), 64, 64, &vec![frame * 80; 64 * 64 * 3]).unwrap();
        }
        let out = dir.join("clip.mp4");
        let id = start(&dir, 24.0, &out).unwrap();
        let outcome = loop {
            match poll(id).unwrap() {
                Poll::Running(_) => std::thread::sleep(std::time::Duration::from_millis(20)),
                other => break other,
            }
        };
        match outcome {
            Poll::Done(path) => assert!(path == out && out.metadata().unwrap().len() > 0),
            Poll::Failed(message) => panic!("encode failed: {message}"),
            Poll::Running(_) => unreachable!(),
        }
        assert!(!out.with_extension("part.mp4").exists() && poll(id).is_err(), "a finished job is forgotten");

        // A cancelled encode leaves no partial file.
        let second = start(&dir, 24.0, &dir.join("again.mp4")).unwrap();
        cancel(second);
        assert!(!dir.join("again.part.mp4").exists() && !dir.join("again.mp4").exists());
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
