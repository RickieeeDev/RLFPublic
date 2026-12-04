//! Training configs (`configs/*.toml`): listing, reading as JSON, and writing back. Writes go
//! through `toml_edit`, so comments, key order and formatting of the untouched parts are kept.

use crate::settings;
use serde::Serialize;
use serde_json::{Map, Value as Json};
use std::path::{Path, PathBuf};
use toml_edit::{Array, ArrayOfTables, DocumentMut, InlineTable, Item, Table, Value};

pub fn config_files(root: &Path) -> Vec<PathBuf> {
    let mut files: Vec<PathBuf> = std::fs::read_dir(root.join("configs"))
        .map(|rd| rd.filter_map(|e| e.ok()).map(|e| e.path()).filter(|p| p.extension().is_some_and(|x| x == "toml")).collect())
        .unwrap_or_default();
    files.sort();
    files
}

/// The `checkpoint_dir` of a config file, if it parses
pub fn checkpoint_dir(path: &Path) -> Option<String> {
    let text = std::fs::read_to_string(path).ok()?;
    let v: toml::Table = toml::from_str(&text).ok()?;
    v.get("checkpoint_dir")?.as_str().map(str::to_string)
}

#[derive(Serialize)]
pub struct ConfigEntry {
    pub path: String,
    pub name: String,
    pub checkpoint_dir: Option<String>,
    pub modified: Option<f64>,
    /// Arena groups and agent count, for the list
    pub arenas: Vec<Json>,
    pub error: Option<String>,
}

pub fn list(root: &Path) -> Vec<ConfigEntry> {
    config_files(root)
        .into_iter()
        .map(|p| {
            let parsed = std::fs::read_to_string(&p).map_err(|e| e.to_string()).and_then(|t| toml::from_str::<toml::Table>(&t).map_err(|e| e.message().to_string()));
            let (checkpoint_dir, arenas, error) = match parsed {
                Ok(t) => {
                    let arenas = t.get("arenas").and_then(|a| a.as_array()).map(|a| a.iter().filter_map(|g| serde_json::to_value(g).ok()).collect()).unwrap_or_default();
                    (t.get("checkpoint_dir").and_then(|v| v.as_str()).map(str::to_string), arenas, None)
                }
                Err(e) => (None, Vec::new(), Some(e)),
            };
            ConfigEntry {
                path: settings::relative(root, &p),
                name: p.file_stem().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default(),
                checkpoint_dir,
                modified: settings::modified(&p),
                arenas,
                error,
            }
        })
        .collect()
}

#[derive(Serialize)]
pub struct ConfigFile {
    pub text: String,
    /// The parsed values, or None with `error` when the text does not parse
    pub value: Option<Json>,
    pub error: Option<String>,
}

pub fn parse(text: String) -> ConfigFile {
    match toml::from_str::<toml::Table>(&text) {
        Ok(t) => ConfigFile { value: serde_json::to_value(t).ok(), error: None, text },
        Err(e) => ConfigFile { value: None, error: Some(e.to_string()), text },
    }
}

pub fn read(path: &Path) -> Result<ConfigFile, String> {
    std::fs::read_to_string(path).map(parse).map_err(|e| format!("{}: {e}", path.display()))
}

/// Writes text as is, after checking that it parses
pub fn write_text(path: &Path, text: &str) -> Result<ConfigFile, String> {
    toml::from_str::<toml::Table>(text).map_err(|e| e.to_string())?;
    std::fs::write(path, text).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(parse(text.to_string()))
}

/// The text of `base` changed to hold exactly `value` (keys missing from it are removed), keeping
/// its comments and formatting
pub fn render_value(base: &str, value: &Json) -> Result<String, String> {
    let mut doc: DocumentMut = base.parse().map_err(|e: toml_edit::TomlError| format!("the TOML does not parse: {e}"))?;
    let obj = value.as_object().ok_or("expected a table")?;
    merge_table(doc.as_table_mut(), obj)?;
    Ok(doc.to_string())
}

/// Makes the file hold exactly `value`, keeping the comments and formatting of the file on disk
pub fn write_value(path: &Path, value: &Json) -> Result<ConfigFile, String> {
    let old = std::fs::read_to_string(path).unwrap_or_default();
    write_text(path, &render_value(&old, value)?)
}

fn merge_table(table: &mut Table, obj: &Map<String, Json>) -> Result<(), String> {
    let gone: Vec<String> = table.iter().map(|(k, _)| k.to_string()).filter(|k| obj.get(k).is_none_or(Json::is_null)).collect();
    for k in gone {
        table.remove(&k);
    }
    for (k, v) in obj {
        match v {
            Json::Null => {}
            Json::Object(o) => {
                if !table.get(k).is_some_and(Item::is_table) {
                    table.insert(k, Item::Table(Table::new()));
                }
                merge_table(table[k.as_str()].as_table_mut().expect("just made a table"), o)?;
            }
            Json::Array(a) if !a.is_empty() && a.iter().all(Json::is_object) => {
                // An array of tables ([[arenas]]): keep each existing table's comments by position
                let old = table.get(k).and_then(Item::as_array_of_tables).cloned();
                let mut aot = ArrayOfTables::new();
                for (i, o) in a.iter().enumerate() {
                    let mut t = old.as_ref().and_then(|x| x.get(i).cloned()).unwrap_or_default();
                    merge_table(&mut t, o.as_object().expect("checked"))?;
                    aot.push(t);
                }
                table.insert(k, Item::ArrayOfTables(aot));
            }
            _ => {
                let old = table.get_mut(k).and_then(Item::as_value_mut);
                let was_float = old.as_ref().is_some_and(|o| o.is_float() || o.as_array().is_some_and(|a| a.iter().any(Value::is_float)));
                let mut new = to_value(v, was_float)?;
                match old {
                    Some(old) => {
                        // Same value: leave its text alone (e.g. 1e-4 stays 1e-4)
                        if !same(old, &new) {
                            *new.decor_mut() = old.decor().clone();
                            *old = new;
                        }
                    }
                    None => {
                        table.insert(k, toml_edit::value(new));
                    }
                }
            }
        }
    }
    Ok(())
}

fn same(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Float(x), Value::Float(y)) => x.value() == y.value(),
        (Value::Float(x), Value::Integer(y)) | (Value::Integer(y), Value::Float(x)) => *x.value() == *y.value() as f64,
        (Value::Integer(x), Value::Integer(y)) => x.value() == y.value(),
        (Value::String(x), Value::String(y)) => x.value() == y.value(),
        (Value::Boolean(x), Value::Boolean(y)) => x.value() == y.value(),
        (Value::Array(x), Value::Array(y)) => x.len() == y.len() && x.iter().zip(y.iter()).all(|(a, b)| same(a, b)),
        _ => false,
    }
}

/// A JSON value as TOML. JSON has one number type: whole numbers become floats where the file
/// had floats (so `goal = 250.0` stays a float), integers otherwise.
fn to_value(v: &Json, float: bool) -> Result<Value, String> {
    Ok(match v {
        Json::Bool(b) => Value::from(*b),
        Json::Number(n) => match n.as_i64() {
            Some(i) if !float => Value::from(i),
            _ => Value::from(n.as_f64().ok_or("number out of range")?),
        },
        Json::String(s) => Value::from(s.as_str()),
        Json::Array(a) => {
            let mut arr = Array::new();
            for x in a {
                arr.push_formatted(to_value(x, float)?.decorated(if arr.is_empty() { "" } else { " " }, ""));
            }
            Value::Array(arr)
        }
        Json::Object(o) => {
            let mut t = InlineTable::new();
            for (k, x) in o {
                t.insert(k, to_value(x, false)?);
            }
            Value::InlineTable(t)
        }
        Json::Null => return Err("null value".into()),
    })
}

/// A new config: a copy of `from`, or a minimal valid one
pub fn create(root: &Path, name: &str, from: Option<&Path>) -> Result<String, String> {
    let name = name.trim().trim_end_matches(".toml");
    if name.is_empty() || name.contains(['/', '\\', ':']) {
        return Err("use a plain file name".into());
    }
    let path = root.join("configs").join(format!("{name}.toml"));
    if path.exists() {
        return Err(format!("configs/{name}.toml already exists"));
    }
    let text = match from {
        Some(src) => {
            let text = std::fs::read_to_string(src).map_err(|e| e.to_string())?;
            // Point the copy at its own checkpoints, so it doesn't resume the original's run
            let mut doc: DocumentMut = text.parse().map_err(|e: toml_edit::TomlError| e.to_string())?;
            if let Some(v) = doc.get_mut("checkpoint_dir").and_then(Item::as_value_mut) {
                let decor = v.decor().clone();
                *v = Value::from(format!("checkpoints/{name}"));
                *v.decor_mut() = decor;
            }
            doc.to_string()
        }
        None => format!("# rlf training config\n\ncheckpoint_dir = \"checkpoints/{name}\"\n\n[[arenas]]\nmode = \"soccar\"\nblue = 1\norange = 1\ncount = 1024\n"),
    };
    std::fs::create_dir_all(root.join("configs")).map_err(|e| e.to_string())?;
    std::fs::write(&path, text).map_err(|e| e.to_string())?;
    Ok(settings::relative(root, &path))
}

pub fn rename(root: &Path, path: &Path, name: &str) -> Result<String, String> {
    let name = name.trim().trim_end_matches(".toml");
    if name.is_empty() || name.contains(['/', '\\', ':']) {
        return Err("use a plain file name".into());
    }
    let to = path.with_file_name(format!("{name}.toml"));
    if to.exists() {
        return Err(format!("{name}.toml already exists"));
    }
    std::fs::rename(path, &to).map_err(|e| e.to_string())?;
    Ok(settings::relative(root, &to))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn roundtrip(text: &str, value: Json) -> String {
        let mut doc: DocumentMut = text.parse().unwrap();
        merge_table(doc.as_table_mut(), value.as_object().unwrap()).unwrap();
        doc.to_string()
    }

    #[test]
    fn keeps_comments_and_float_style() {
        let text = "# top\nseed = -1\ntick_skip = 6   # ticks\n\n[ppo]\npolicy_lr = 1e-4 # lr\nepochs = 2\n\n[rewards]\ngoal = 250.0\n";
        let out = roundtrip(text, json!({"seed": -1, "tick_skip": 8, "ppo": {"policy_lr": 0.0001, "epochs": 3}, "rewards": {"goal": 300}}));
        assert!(out.contains("# top"));
        assert!(out.contains("tick_skip = 8   # ticks"), "{out}");
        assert!(out.contains("policy_lr = 1e-4 # lr"), "unchanged values keep their text: {out}");
        assert!(out.contains("epochs = 3"));
        assert!(out.contains("goal = 300.0"), "floats stay floats: {out}");
    }

    #[test]
    fn removes_missing_keys_and_rewrites_arenas() {
        let text = "seed = 1\nthreads = 4\n\n[[arenas]]\nmode = \"soccar\" # first\nblue = 1\norange = 1\ncount = 8\n";
        let out = roundtrip(text, json!({"seed": 1, "arenas": [{"mode": "soccar", "blue": 2, "orange": 2, "count": 8}, {"mode": "hoops", "blue": 1, "orange": 1, "count": 4}]}));
        assert!(!out.contains("threads"));
        assert!(out.contains("mode = \"soccar\" # first"));
        assert!(out.contains("blue = 2"));
        assert!(out.contains("mode = \"hoops\""));
        let parsed: toml::Table = toml::from_str(&out).unwrap();
        assert_eq!(parsed["arenas"].as_array().unwrap().len(), 2);
    }

    #[test]
    fn reward_with_shaping_is_an_array() {
        let out = roundtrip("[rewards]\ntouch = 5.0\n", json!({"rewards": {"touch": [5.0, 0.3, 0.5]}}));
        assert!(out.contains("touch = [5.0, 0.3, 0.5]"), "{out}");
    }
}
