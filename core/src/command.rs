//! The typed command line. One short line of plain words becomes one action for the shell to run.
//! The grammar is closed: text is matched against fixed words and parsed as numbers, and the only
//! free text is an object's name. Nothing typed here is ever evaluated as code.

use serde_json::{json, Value};

pub const HELP: &str = "Commands: hero <name> | hero selected | frame hero | fit | preview | render [draft|final] | resume | \
show | cancel | more depth | less depth | focus nearer | focus farther | frames <start> <end> | frame <n> | set <name> <value> | sync";

const SETTINGS: &str = "focus, scene-focus, offset, smooth, cone, min-cone, sharp, soft, margin, framing, quality, dof, fit-to, live";

fn number(word: &str, low: f64, high: f64, what: &str) -> Result<f64, String> {
    match word.trim_end_matches(['°', '%']).parse::<f64>() {
        Ok(value) if value.is_finite() && (low..=high).contains(&value) => Ok(value),
        _ => Err(format!("{what} needs a number from {low} to {high}, not '{word}'")),
    }
}

fn whole(word: &str, low: i64, high: i64, what: &str) -> Result<i64, String> {
    match word.parse::<i64>() {
        Ok(value) if (low..=high).contains(&value) => Ok(value),
        _ => Err(format!("{what} needs a whole number from {low} to {high}, not '{word}'")),
    }
}

fn choice(word: &str, options: &[&str], what: &str) -> Result<String, String> {
    if options.contains(&word) {
        Ok(word.to_uppercase())
    } else {
        Err(format!("{what} is one of: {}", options.join(", ")))
    }
}

fn switch(word: &str, what: &str) -> Result<bool, String> {
    match word {
        "on" | "yes" | "true" => Ok(true),
        "off" | "no" | "false" => Ok(false),
        _ => Err(format!("{what} is on or off")),
    }
}

fn set(name: &str, value: &str) -> Result<Value, String> {
    let assign = |property: &str, value: Value| -> Result<Value, String> { Ok(json!({ "do": "set", "values": { property: value } })) };
    match name {
        "focus" => assign("focus_bias", json!(number(value, 0.0, 1.0, "focus")?)),
        "scene-focus" => assign("scene_focus", json!(number(value, 0.0, 1.0, "scene-focus")?)),
        "offset" => assign("focus_offset", json!(number(value, -1.0e6, 1.0e6, "offset")?)),
        "smooth" => assign("focus_smooth", json!(whole(value, 0, 240, "smooth")?)),
        "cone" if value == "auto" => assign("auto_cone", json!(true)),
        "cone" => Ok(json!({ "do": "set", "values": { "auto_cone": false, "cone": number(value, 1.0, 120.0, "cone")? } })),
        "min-cone" => assign("min_cone", json!(number(value, 1.0, 120.0, "min-cone")?)),
        "sharp" => assign("sharp_px", json!(number(value, 0.1, 100.0, "sharp")?)),
        "soft" => assign("soft_px", json!(number(value, 0.1, 100.0, "soft")?)),
        "margin" => assign("margin", json!(number(value, 0.0, 1.0, "margin")?)),
        "framing" => assign("framing", json!(choice(value, &["full", "bust", "head"], "framing")?)),
        "quality" => assign("quality", json!(choice(value, &["draft", "final"], "quality")?)),
        "fit-to" => assign("fit_to", json!(choice(value, &["hero", "scene"], "fit-to")?)),
        "live" => assign("live", json!(switch(value, "live")?)),
        "dof" => match switch(value, "dof") {
            Ok(on) => assign("dof_assist", json!(on)),
            Err(_) => Ok(json!({ "do": "set", "values": { "dof_assist": true, "dof_strength": number(value, 0.1, 8.0, "dof")? } })),
        },
        _ => Err(format!("Unknown setting '{name}'. Settings: {SETTINGS}")),
    }
}

/// Parses one command line into an action.
pub fn parse(line: &str) -> Result<Value, String> {
    let line = line.trim();
    if line.len() > 300 {
        return Err("That command is too long".into());
    }
    let lower = line.to_lowercase();
    let words: Vec<&str> = lower.split_whitespace().collect();
    let nudge = |what: &str, direction: i32| -> Result<Value, String> { Ok(json!({ "do": "nudge", "what": what, "direction": direction })) };
    match words.as_slice() {
        [] => Err(HELP.into()),
        ["help"] | ["?"] => Ok(json!({ "do": "help", "text": HELP })),
        ["hero", "selected"] | ["set", "hero"] => Ok(json!({ "do": "hero", "pick": "selected" })),
        ["hero", "none"] | ["hero", "clear"] | ["clear", "hero"] => Ok(json!({ "do": "hero", "pick": "none" })),
        ["hero", _, ..] => {
            // The name keeps the capitals and spaces the user typed.
            let name = line[line.char_indices().find(|(_, c)| c.is_whitespace()).map_or(line.len(), |(i, _)| i)..].trim();
            Ok(json!({ "do": "hero", "name": name }))
        }
        ["frame", "hero"] => Ok(json!({ "do": "frame_hero" })),
        ["fit"] | ["fit", "key", "scene"] => Ok(json!({ "do": "fit" })),
        ["preview"] | ["preview", "frame"] => Ok(json!({ "do": "preview" })),
        ["render"] | ["render", "key", "scene"] => Ok(json!({ "do": "render" })),
        ["render", quality] => Ok(json!({ "do": "render", "quality": choice(quality, &["draft", "final"], "render quality")? })),
        ["resume"] | ["resume", "render"] => Ok(json!({ "do": "render", "resume": true })),
        ["show"] | ["show", "on", "go"] => Ok(json!({ "do": "show" })),
        ["cancel"] | ["stop"] => Ok(json!({ "do": "cancel" })),
        ["sync"] | ["sync", "device"] => Ok(json!({ "do": "sync" })),
        ["more", "depth"] | ["depth", "more"] | ["deeper"] => nudge("depth", 1),
        ["less", "depth"] | ["depth", "less"] | ["flatter"] => nudge("depth", -1),
        ["focus", "nearer"] | ["focus", "closer"] | ["focus", "forward"] => nudge("focus", -1),
        ["focus", "farther"] | ["focus", "further"] | ["focus", "back"] => nudge("focus", 1),
        ["frames", start, end] => {
            let (start, end) = (whole(start, 0, 1_048_574, "frames")?, whole(end, 0, 1_048_574, "frames")?);
            if end < start {
                return Err("frames needs the start before the end".into());
            }
            Ok(json!({ "do": "frames", "start": start, "end": end }))
        }
        ["frame", n] => Ok(json!({ "do": "goto", "frame": whole(n, 0, 1_048_574, "frame")? })),
        ["set", name, value] => set(name, value),
        ["set", ..] => Err(format!("Use: set <name> <value>. Settings: {SETTINGS}")),
        [first, ..] => Err(format!("Unknown command '{first}'. {HELP}")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plain_words_become_actions() {
        assert_eq!(parse("  Fit ").unwrap(), json!({ "do": "fit" }));
        assert_eq!(parse("render draft").unwrap(), json!({ "do": "render", "quality": "DRAFT" }));
        assert_eq!(parse("RESUME").unwrap(), json!({ "do": "render", "resume": true }));
        assert_eq!(parse("more depth").unwrap(), json!({ "do": "nudge", "what": "depth", "direction": 1 }));
        assert_eq!(parse("focus nearer").unwrap(), json!({ "do": "nudge", "what": "focus", "direction": -1 }));
        assert_eq!(parse("frames 1 120").unwrap(), json!({ "do": "frames", "start": 1, "end": 120 }));
        assert_eq!(parse("frame 48").unwrap(), json!({ "do": "goto", "frame": 48 }));
        assert_eq!(parse("frame hero").unwrap(), json!({ "do": "frame_hero" }));
    }

    #[test]
    fn hero_names_keep_their_spelling() {
        assert_eq!(parse("hero Robot Arm.001").unwrap(), json!({ "do": "hero", "name": "Robot Arm.001" }));
        assert_eq!(parse("hero   Suzanne").unwrap(), json!({ "do": "hero", "name": "Suzanne" }));
        assert_eq!(parse("hero selected").unwrap(), json!({ "do": "hero", "pick": "selected" }));
        assert_eq!(parse("hero none").unwrap(), json!({ "do": "hero", "pick": "none" }));
    }

    #[test]
    fn settings_are_typed_and_bounded() {
        assert_eq!(parse("set cone 30").unwrap(), json!({ "do": "set", "values": { "auto_cone": false, "cone": 30.0 } }));
        assert_eq!(parse("set cone 30°").unwrap()["values"]["cone"], 30.0);
        assert_eq!(parse("set cone auto").unwrap(), json!({ "do": "set", "values": { "auto_cone": true } }));
        assert_eq!(parse("set framing head").unwrap()["values"]["framing"], "HEAD");
        assert_eq!(parse("set dof off").unwrap()["values"]["dof_assist"], false);
        assert_eq!(parse("set dof 1.5").unwrap(), json!({ "do": "set", "values": { "dof_assist": true, "dof_strength": 1.5 } }));
        assert_eq!(parse("set smooth 12").unwrap()["values"]["focus_smooth"], 12);
        assert!(parse("set cone 500").unwrap_err().contains("from 1 to 120"));
        assert!(parse("set smooth 1.5").unwrap_err().contains("whole number"));
        assert!(parse("set focus nan").is_err() && parse("set focus inf").is_err());
        assert!(parse("set colour red").unwrap_err().contains("Settings:"));
    }

    #[test]
    fn mistakes_explain_themselves_and_nothing_is_executed() {
        assert!(parse("rendr").unwrap_err().contains("Unknown command 'rendr'"));
        assert!(parse("").unwrap_err().starts_with("Commands:"));
        assert!(parse("frames 20 10").unwrap_err().contains("start before"));
        assert!(parse("frames 1 99999999").is_err());
        assert!(parse(&"x".repeat(400)).unwrap_err().contains("too long"));
        // Text that looks like code is only ever an unknown word or an object's name.
        assert!(parse("__import__('os').system('id')").is_err());
        assert_eq!(parse("hero $(rm -rf ~)").unwrap()["name"], "$(rm -rf ~)");
    }
}
