use std::collections::HashMap;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

pub const DEFAULT_PROVIDER_ID: &str = "openai";

const BUILTIN: &[(&str, &str)] = &[
  ("openai", include_str!("../providers/openai.ron")),
  ("openrouter", include_str!("../providers/openrouter.ron")),
  ("deepseek", include_str!("../providers/deepseek.ron")),
  ("mistral", include_str!("../providers/mistral.ron")),
  ("xai", include_str!("../providers/xai.ron")),
  ("groq", include_str!("../providers/groq.ron")),
  ("nvidia", include_str!("../providers/nvidia.ron")),
  ("sambanova", include_str!("../providers/sambanova.ron")),
  ("gemini", include_str!("../providers/gemini.ron")),
  ("together", include_str!("../providers/together.ron")),
  ("fireworks", include_str!("../providers/fireworks.ron")),
  ("opencode", include_str!("../providers/opencode.ron")),
  ("ollama", include_str!("../providers/ollama.ron")),
  ("lmstudio", include_str!("../providers/lmstudio.ron")),
  ("vllm", include_str!("../providers/vllm.ron")),
  ("llamacpp", include_str!("../providers/llamacpp.ron")),
];

fn tools_by_default() -> bool {
  true
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Model {
  pub id: String,
  pub name: String,
  #[serde(default = "tools_by_default")]
  pub tools: bool,
}

impl Default for Model {
  fn default() -> Self {
    Self { id: String::new(), name: String::new(), tools: true }
  }
}

impl Model {
  pub fn new(id: impl Into<String>, name: impl Into<String>, tools: bool) -> Self {
    Self { id: id.into(), name: name.into(), tools }
  }
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Provider {
  pub id: String,
  pub name: String,
  pub base_url: String,
  pub api_key_env: Vec<String>,
  pub models: Vec<Model>,
}

impl Provider {
  pub fn model(&self, id: &str) -> Option<&Model> {
    self.models.iter().find(|m| m.id == id)
  }
}

#[derive(Debug, Clone, Default)]
pub struct Catalog {
  providers: Vec<Provider>,
  errors: Vec<String>,
  user_files: HashMap<String, PathBuf>,
}

impl Catalog {
  pub fn load(user_dir: Option<&Path>) -> Self {
    let mut catalog = Self { providers: Vec::new(), errors: Vec::new(), user_files: HashMap::new() };
    for provider in builtin() {
      catalog.insert(provider, None);
    }

    let Some(dir) = user_dir else {
      return catalog;
    };
    let entries = match std::fs::read_dir(dir) {
      Ok(entries) => entries,
      Err(e) if e.kind() == std::io::ErrorKind::NotFound => return catalog,
      Err(e) => {
        catalog.errors.push(format!("{}: {e}", dir.display()));
        return catalog;
      }
    };
    for entry in entries.flatten() {
      let path = entry.path();
      if path.extension().and_then(|e| e.to_str()) != Some("ron") {
        continue;
      }
      let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("provider").to_string();
      let text = match std::fs::read_to_string(&path) {
        Ok(text) => text,
        Err(e) => {
          catalog.errors.push(format!("{name}: {e}"));
          continue;
        }
      };
      match parse_provider(&text) {
        Ok(provider) if provider.id.trim().is_empty() => catalog.errors.push(format!("{name}: missing provider id")),
        Ok(provider) => catalog.insert(provider, Some(path.clone())),
        Err(e) => catalog.errors.push(format!("{name}: {e}")),
      }
    }
    catalog
  }

  pub fn builtin_count() -> usize {
    BUILTIN.len()
  }

  pub fn providers(&self) -> &[Provider] {
    &self.providers
  }

  pub fn errors(&self) -> &[String] {
    &self.errors
  }

  pub fn provider(&self, id: &str) -> Option<&Provider> {
    self.providers.iter().find(|p| p.id == id)
  }

  pub fn api_key(&self, provider_id: &str, configured: &str) -> String {
    if !configured.trim().is_empty() {
      return configured.to_string();
    }
    self.provider(provider_id)
      .and_then(|p| p.api_key_env.iter().find_map(|name| std::env::var(name).ok()))
      .map(|v| v.trim().to_string())
      .filter(|v| !v.is_empty())
      .unwrap_or_default()
  }

  pub fn user_file(&self, id: &str) -> Option<&Path> {
    self.user_files.get(id).map(PathBuf::as_path)
  }

  pub fn is_user(&self, id: &str) -> bool {
    self.user_files.contains_key(id)
  }

  pub fn save_user_provider(dir: &Path, current: Option<&Path>, text: &str) -> Result<PathBuf, String> {
    let provider = parse_provider(text).map_err(|e| format!("invalid provider: {e}"))?;
    if provider.id.trim().is_empty() {
      return Err("provider id is empty".into());
    }
    if provider.name.trim().is_empty() {
      return Err("provider name is empty".into());
    }
    std::fs::create_dir_all(dir).map_err(|e| format!("cannot create {}: {e}", dir.display()))?;
    let path = dir.join(provider_filename(&provider.id));
    if path.extension().and_then(|e| e.to_str()) != Some("ron") {
      return Err("provider file must be a .ron file".into());
    }
    let tmp = dir.join(format!(".{}.tmp", path.file_name().and_then(|n| n.to_str()).unwrap_or("provider")));
    std::fs::write(&tmp, text).map_err(|e| format!("cannot write {}: {e}", tmp.display()))?;
    std::fs::rename(&tmp, &path).map_err(|e| format!("cannot replace {}: {e}", path.display()))?;
    if let Some(old) = current
      && old != path
      && old.extension().and_then(|e| e.to_str()) == Some("ron")
      && old.parent() == Some(dir)
    {
      let _ = std::fs::remove_file(old);
    }
    Ok(path)
  }

  pub fn delete_user_provider(dir: &Path, path: &Path) -> Result<(), String> {
    let Some(name) = path.file_name() else {
      return Err("provider file has no name".into());
    };
    if path.extension().and_then(|e| e.to_str()) != Some("ron") {
      return Err("only .ron provider files can be deleted".into());
    }
    let safe = dir.join(name);
    if safe != path {
      return Err("provider file is outside the providers directory".into());
    }
    std::fs::remove_file(&safe).map_err(|e| format!("cannot delete {}: {e}", safe.display()))
  }

  fn insert(&mut self, provider: Provider, source: Option<PathBuf>) {
    let id = provider.id.clone();
    if let Some(index) = self.providers.iter().position(|p| p.id == id) {
      self.providers[index] = provider;
    } else {
      self.providers.push(provider);
    }
    match source {
      Some(path) => {
        self.user_files.insert(id, path);
      }
      None => {
        self.user_files.remove(&id);
      }
    }
  }
}

fn provider_filename(id: &str) -> String {
  let stem: String = id
    .chars()
    .map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '_' { c } else { '_' })
    .collect();
  format!("{}.ron", if stem.is_empty() { "provider" } else { &stem })
}

pub fn parse_provider(text: &str) -> Result<Provider, ron::error::SpannedError> {
  ron::from_str(text)
}

pub fn builtin() -> Vec<Provider> {
  BUILTIN.iter().filter_map(|(_, text)| parse_provider(text).ok()).collect()
}

pub fn default_provider() -> Provider {
  builtin().into_iter().find(|p| p.id == DEFAULT_PROVIDER_ID).unwrap_or_default()
}

#[cfg(test)]
mod tests {
  use super::*;
  use std::sync::atomic::{AtomicUsize, Ordering};

  static NEXT: AtomicUsize = AtomicUsize::new(0);

  #[test]
  fn every_builtin_provider_parses() {
    assert_eq!(builtin().len(), BUILTIN.len());
    let openai = default_provider();
    assert_eq!(openai.id, DEFAULT_PROVIDER_ID);
    assert!(openai.models.iter().any(|m| m.id == "gpt-4o-mini"));
    let opencode = builtin().into_iter().find(|p| p.id == "opencode").unwrap();
    assert_eq!(opencode.name, "OpenCode");
    assert_eq!(opencode.base_url, "https://opencode.ai/inference/openai/v1");
    assert!(opencode.api_key_env.iter().any(|name| name == "OPENCODE_API_KEY"));
    let nvidia = builtin().into_iter().find(|p| p.id == "nvidia").unwrap();
    assert_eq!(nvidia.base_url, "https://integrate.api.nvidia.com/v1");
    assert!(nvidia.api_key_env.iter().any(|name| name == "NVIDIA_API_KEY"));
    assert!(nvidia.models.iter().any(|m| m.id == "nvidia/nemotron-3.5-super-vl-120b-a12b" && m.tools));
    let sambanova = builtin().into_iter().find(|p| p.id == "sambanova").unwrap();
    assert_eq!(sambanova.base_url, "https://api.sambanova.ai/v1");
    assert!(sambanova.api_key_env.iter().any(|name| name == "SAMBANOVA_API_KEY"));
    assert!(sambanova.models.iter().any(|m| m.id == "gpt-oss-120b" && m.tools));
    let gemini = builtin().into_iter().find(|p| p.id == "gemini").unwrap();
    assert_eq!(gemini.base_url, "https://generativelanguage.googleapis.com/v1beta/openai/");
    assert!(gemini.api_key_env.iter().any(|name| name == "GEMINI_API_KEY"));
    assert!(gemini.models.iter().any(|m| m.id == "gemini-3.8-flash" && m.tools));
  }

  #[test]
  fn a_user_provider_can_be_added_and_can_override_an_id() {
    let dir = std::env::temp_dir().join(format!("muramasa-provider-test-{}", NEXT.fetch_add(1, Ordering::Relaxed)));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("mine.ron"), "(id: \"mine\", name: \"Mine\", base_url: \"https://mine/v1\", models: [(id: \"m1\", name: \"M1\")])").unwrap();
    std::fs::write(dir.join("openai.ron"), "(id: \"openai\", name: \"OpenAI override\", base_url: \"https://proxy/v1\", models: [])").unwrap();

    let catalog = Catalog::load(Some(&dir));
    assert_eq!(catalog.provider("mine").unwrap().base_url, "https://mine/v1");
    assert_eq!(catalog.provider("openai").unwrap().name, "OpenAI override");
    assert!(catalog.is_user("mine"));
    assert!(catalog.is_user("openai"));
    assert_eq!(catalog.user_file("mine"), Some(dir.join("mine.ron").as_path()));
    assert!(catalog.errors().is_empty());

    let _ = std::fs::remove_dir_all(&dir);
  }

  #[test]
  fn a_bad_user_file_is_reported_not_fatal() {
    let dir = std::env::temp_dir().join(format!("muramasa-provider-test-{}", NEXT.fetch_add(1, Ordering::Relaxed)));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("bad.ron"), "not a provider").unwrap();

    let catalog = Catalog::load(Some(&dir));
    assert_eq!(catalog.errors().len(), 1);
    assert_eq!(catalog.providers().len(), Catalog::builtin_count());

    let _ = std::fs::remove_dir_all(&dir);
  }

  #[test]
  fn a_provider_with_unknown_fields_is_rejected() {
    let dir = std::env::temp_dir().join(format!("muramasa-provider-test-{}", NEXT.fetch_add(1, Ordering::Relaxed)));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let text = "(id: \"old-provider\", name: \"Old\", base_url: \"http://old/v1\", kind: legacy, command: \"agent\", models: [])";
    std::fs::write(dir.join("old-provider.ron"), text).unwrap();

    let catalog = Catalog::load(Some(&dir));
    assert_eq!(catalog.errors().len(), 1);
    assert!(catalog.provider("old-provider").is_none());

    let _ = std::fs::remove_dir_all(&dir);
  }

  #[test]
  fn a_user_provider_can_be_saved_reloaded_and_deleted() {
    let dir = std::env::temp_dir().join(format!("muramasa-provider-test-{}", NEXT.fetch_add(1, Ordering::Relaxed)));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let text = "(id: \"mine\", name: \"Mine\", base_url: \"https://mine/v1\", models: [(id: \"m1\", name: \"M1\")])";
    let path = Catalog::save_user_provider(&dir, None, text).unwrap();
    assert_eq!(path, dir.join("mine.ron"));

    let catalog = Catalog::load(Some(&dir));
    assert!(catalog.is_user("mine"));
    assert_eq!(catalog.provider("mine").unwrap().base_url, "https://mine/v1");

    Catalog::delete_user_provider(&dir, &path).unwrap();
    let catalog = Catalog::load(Some(&dir));
    assert!(!catalog.is_user("mine"));
    assert!(catalog.errors().is_empty());

    let _ = std::fs::remove_dir_all(&dir);
  }

  #[test]
  fn provider_files_are_validated_before_writing() {
    let dir = std::env::temp_dir().join(format!("muramasa-provider-test-{}", NEXT.fetch_add(1, Ordering::Relaxed)));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    assert!(Catalog::save_user_provider(&dir, None, "not a provider").is_err());
    assert!(Catalog::save_user_provider(&dir, None, "(id: \"\", name: \"X\", base_url: \"\", models: [])").is_err());
    assert!(Catalog::save_user_provider(&dir, None, "(id: \"x\", name: \"\", base_url: \"\", models: [])").is_err());
    assert!(std::fs::read_dir(&dir).unwrap().next().is_none());
    assert!(Catalog::delete_user_provider(&dir, &dir.join("..").join("bad.ron")).is_err());

    let _ = std::fs::remove_dir_all(&dir);
  }

  #[test]
  fn provider_ids_are_sanitised_into_filenames() {
    assert_eq!(provider_filename("openai"), "openai.ron");
    assert_eq!(provider_filename("../escape"), "___escape.ron");
    assert_eq!(provider_filename("my/provider"), "my_provider.ron");
  }
}
