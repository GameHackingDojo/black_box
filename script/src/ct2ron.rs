use quick_xml::events::Event;
use quick_xml::Reader;
use serde::{Deserialize, Serialize};
use std::path::Path;

#[derive(Debug, Serialize)]
pub struct CtFile {
  pub ct_entries: Vec<CtEntry>,
  pub saved_locations: Vec<SavedLocation>,
  pub structures: Vec<Structure>,
  pub userdefined_symbols: Option<String>,
}

#[derive(Debug, Serialize)]
pub struct CtEntry {
  pub id: String,
  pub description: String,
  pub variable_type: Option<String>,
  pub address: Option<String>,
  pub offsets: Vec<String>,
  pub show_as_signed: Option<bool>,
  pub show_as_hex: Option<bool>,
  pub color: Option<String>,
  pub group_header: Option<bool>,
  pub options: Option<String>,
  pub last_state: Option<String>,
  pub assembler_script: Option<String>,
  pub lua_script: Option<String>,
  pub dropdown_list: Option<String>,
  pub hotkeys: Vec<Hotkey>,
  pub ct_entries: Vec<CtEntry>,
}

#[derive(Debug, Serialize)]
pub struct Hotkey {
  pub action: Option<String>,
  pub keys: Vec<String>,
  pub description: Option<String>,
  pub id: Option<String>,
  /// Operand for the value verbs, e.g. the `10000` of `Set Value`.
  ///
  /// CE writes this as its own element beside `<Action>`.  It is not part of the
  /// action string, so a reader that only looks at `<Action>` sees a `Set Value`
  /// hotkey with nothing to set.
  pub value: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SavedLocation {
  pub description: String,
  pub address_string: String,
  pub before: Vec<String>,
  pub actual: Vec<String>,
  pub after: Vec<String>,
  #[serde(default)]
  pub version: u32,
  #[serde(default)]
  pub last_modified: String,
  #[serde(default)]
  pub signature: String,
}

#[derive(Debug, Serialize)]
pub struct Structure {
  pub name: Option<String>,
  pub elements: Vec<StructureElement>,
}

#[derive(Debug, Serialize)]
pub struct StructureElement {
  pub structure: Option<Box<Structure>>,
}

fn cdata_to_str<'a>(e: &'a quick_xml::events::BytesCData<'a>) -> &'a str {
  std::str::from_utf8(e.as_ref()).unwrap_or("")
}

impl CtFile {
  pub fn from_xml<P: AsRef<Path>>(path: P) -> Result<Self, Box<dyn std::error::Error>> {
    let xml = std::fs::read_to_string(path.as_ref())?;
    Self::from_xml_str(&xml)
  }

  pub fn to_ron_string(&self) -> Result<String, Box<dyn std::error::Error>> {
    Ok(ron::ser::to_string(self)?)
  }

  fn from_xml_str(xml: &str) -> Result<Self, Box<dyn std::error::Error>> {
    let mut reader = Reader::from_str(xml);

    let mut buf = Vec::new();
    let mut ct_entries = Vec::new();
    let mut saved_locations = Vec::new();
    let mut structures = Vec::new();
    let mut userdefined_symbols: Option<String> = None;

    loop {
      match reader.read_event_into(&mut buf) {
        Ok(Event::Start(ref e)) => {
          let tag = String::from_utf8_lossy(e.name().as_ref()).to_string();
          match tag.as_str() {
            "CheatEntries" => {
              ct_entries = parse_ct_entries(&mut reader, &mut buf)?;
            }
            "CheatCodes" => {
              saved_locations = parse_saved_locations(&mut reader, &mut buf)?;
            }
            "Structures" => {
              structures = parse_structures(&mut reader, &mut buf)?;
            }
            "UserdefinedSymbols" => {
              userdefined_symbols = read_text(&mut reader, &mut buf)?;
            }
            _ => {}
          }
        }
        Ok(Event::Empty(_)) => {
          // Self-closing element: carries no text content, so nothing to read.
        }
        Ok(Event::Eof) => break,
        Err(e) => return Err(e.into()),
        _ => {}
      }
      buf.clear();
    }

    Ok(CtFile {
      ct_entries,
      saved_locations,
      structures,
      userdefined_symbols,
    })
  }
}

fn read_text(
  reader: &mut Reader<&[u8]>,
  buf: &mut Vec<u8>,
) -> Result<Option<String>, Box<dyn std::error::Error>> {
  let mut text = String::new();
  loop {
    match reader.read_event_into(buf) {
      Ok(Event::Text(ref e)) => {
        if let Ok(s) = e.unescape() {
          text.push_str(&s);
        }
      }
      Ok(Event::CData(ref e)) => {
        text.push_str(cdata_to_str(e));
      }
      Ok(Event::End(_)) => break,
      Ok(Event::Start(_)) | Ok(Event::Empty(_)) => break,
      Ok(Event::Eof) => break,
      Err(e) => return Err(e.into()),
      _ => {}
    }
    buf.clear();
  }
  let trimmed = text.trim().to_string();
  if trimmed.is_empty() {
    Ok(None)
  } else {
    Ok(Some(trimmed))
  }
}

fn read_text_consuming_end(
  reader: &mut Reader<&[u8]>,
  buf: &mut Vec<u8>,
) -> Result<Option<String>, Box<dyn std::error::Error>> {
  let mut text = String::new();
  loop {
    match reader.read_event_into(buf) {
      Ok(Event::Text(ref e)) => {
        if let Ok(s) = e.unescape() {
          text.push_str(&s);
        }
      }
      Ok(Event::CData(ref e)) => {
        text.push_str(cdata_to_str(e));
      }
      Ok(Event::End(_)) => break,
      Err(e) => return Err(e.into()),
      _ => {}
    }
    buf.clear();
  }
  let trimmed = text.trim().to_string();
  if trimmed.is_empty() {
    Ok(None)
  } else {
    Ok(Some(trimmed))
  }
}

fn read_text_consuming_end_or_empty(
  reader: &mut Reader<&[u8]>,
  buf: &mut Vec<u8>,
) -> Result<String, Box<dyn std::error::Error>> {
  Ok(read_text_consuming_end(reader, buf)?.unwrap_or_default())
}

fn skip_to_end(
  reader: &mut Reader<&[u8]>,
  buf: &mut Vec<u8>,
  target_tag: &str,
) -> Result<(), Box<dyn std::error::Error>> {
  let mut depth = 1;
  loop {
    match reader.read_event_into(buf) {
      Ok(Event::Start(ref e)) => {
        let tag = String::from_utf8_lossy(e.name().as_ref()).to_string();
        if tag == target_tag {
          depth += 1;
        }
      }
      Ok(Event::End(ref e)) => {
        let tag = String::from_utf8_lossy(e.name().as_ref()).to_string();
        if tag == target_tag {
          depth -= 1;
          if depth == 0 {
            break;
          }
        }
      }
      Ok(Event::Eof) => break,
      Err(e) => return Err(e.into()),
      _ => {}
    }
    buf.clear();
  }
  Ok(())
}

fn parse_ct_entries(
  reader: &mut Reader<&[u8]>,
  buf: &mut Vec<u8>,
) -> Result<Vec<CtEntry>, Box<dyn std::error::Error>> {
  let mut entries = Vec::new();
  loop {
    match reader.read_event_into(buf) {
      Ok(Event::Start(ref e)) => {
        let tag = String::from_utf8_lossy(e.name().as_ref()).to_string();
        if tag == "CheatEntry" {
          entries.push(parse_ct_entry(reader, buf)?);
        } else {
          skip_to_end(reader, buf, &tag)?;
        }
      }
      Ok(Event::Empty(_)) => {
        // Self-closing element: carries no text content, so nothing to read.
      }
      Ok(Event::End(ref e)) => {
        let tag = String::from_utf8_lossy(e.name().as_ref()).to_string();
        if tag == "CheatEntries" {
          break;
        }
      }
      Ok(Event::Eof) => break,
      Err(e) => return Err(e.into()),
      _ => {}
    }
    buf.clear();
  }
  Ok(entries)
}

fn parse_ct_entry(
  reader: &mut Reader<&[u8]>,
  buf: &mut Vec<u8>,
) -> Result<CtEntry, Box<dyn std::error::Error>> {
  let mut id = String::new();
  let mut description = String::new();
  let mut variable_type: Option<String> = None;
  let mut address: Option<String> = None;
  let mut offsets: Vec<String> = Vec::new();
  let mut show_as_signed: Option<bool> = None;
  let mut show_as_hex: Option<bool> = None;
  let mut color: Option<String> = None;
  let mut group_header: Option<bool> = None;
  let mut options: Option<String> = None;
  let mut last_state: Option<String> = None;
  let mut assembler_script: Option<String> = None;
  let mut lua_script: Option<String> = None;
  let mut dropdown_list: Option<String> = None;
  let mut hotkeys: Vec<Hotkey> = Vec::new();
  let mut ct_entries: Vec<CtEntry> = Vec::new();

  loop {
    match reader.read_event_into(buf) {
      Ok(Event::Start(ref e)) => {
        let tag = String::from_utf8_lossy(e.name().as_ref()).to_string();
        match tag.as_str() {
          "ID" => {
            id = read_text_consuming_end_or_empty(reader, buf)?;
          }
          "Description" => {
            description = read_text_consuming_end_or_empty(reader, buf)?;
          }
          "VariableType" => {
            variable_type = read_text_consuming_end(reader, buf)?;
          }
          "Address" => {
            address = read_text_consuming_end(reader, buf)?;
          }
          "Offsets" => {
            offsets = parse_offsets(reader, buf)?;
          }
          "ShowAsSigned" => {
            if let Some(s) = read_text_consuming_end(reader, buf)? {
              show_as_signed = Some(s == "1");
            }
          }
          "ShowAsHex" => {
            if let Some(s) = read_text_consuming_end(reader, buf)? {
              show_as_hex = Some(s == "1");
            }
          }
          "Color" => {
            color = read_text_consuming_end(reader, buf)?;
          }
          "GroupHeader" => {
            if let Some(s) = read_text_consuming_end(reader, buf)? {
              group_header = Some(s == "1");
            }
          }
          "Options" => {
            options = read_text_consuming_end(reader, buf)?;
          }
          "LastState" => {
            last_state = read_text_consuming_end(reader, buf)?;
          }
          "AssemblerScript" => {
            assembler_script = read_text_consuming_end(reader, buf)?;
          }
          "LuaScript" => {
            lua_script = read_text_consuming_end(reader, buf)?;
          }
          "DropDownList" => {
            dropdown_list = read_text_consuming_end(reader, buf)?;
          }
          "Hotkeys" => {
            hotkeys.extend(parse_hotkeys(reader, buf)?);
          }
          "Hotkey" => {
            // An unwrapped `<Hotkey>`.  CE always writes the `<Hotkeys>`
            // container around it, but a hand-edited or third-party table need
            // not, and one hotkey is a perfectly good list of one.
            hotkeys.push(parse_hotkey(reader, buf)?);
          }
          "CheatEntries" => {
            ct_entries = parse_ct_entries(reader, buf)?;
          }
          _ => {
            skip_to_end(reader, buf, &tag)?;
          }
        }
      }
      Ok(Event::Empty(_)) => {
        // Self-closing element: carries no text content, so nothing to read.
      }
      Ok(Event::End(ref e)) => {
        let tag = String::from_utf8_lossy(e.name().as_ref()).to_string();
        if tag == "CheatEntry" {
          break;
        }
      }
      Ok(Event::Eof) => break,
      Err(e) => return Err(e.into()),
      _ => {}
    }
    buf.clear();
  }

  Ok(CtEntry {
    id,
    description,
    variable_type,
    address,
    offsets,
    show_as_signed,
    show_as_hex,
    color,
    group_header,
    options,
    last_state,
    assembler_script,
    lua_script,
    dropdown_list,
    hotkeys,
    ct_entries,
  })
}

fn parse_offsets(
  reader: &mut Reader<&[u8]>,
  buf: &mut Vec<u8>,
) -> Result<Vec<String>, Box<dyn std::error::Error>> {
  let mut offsets = Vec::new();
  loop {
    match reader.read_event_into(buf) {
      Ok(Event::Start(ref e)) => {
        let tag = String::from_utf8_lossy(e.name().as_ref()).to_string();
        if tag == "Offset" {
          if let Some(s) = read_text_consuming_end(reader, buf)? {
            offsets.push(s);
          }
        } else {
          skip_to_end(reader, buf, &tag)?;
        }
      }
      Ok(Event::Empty(_)) => {
        // Self-closing element: carries no text content, so nothing to read.
      }
      Ok(Event::End(ref e)) => {
        let tag = String::from_utf8_lossy(e.name().as_ref()).to_string();
        if tag == "Offsets" {
          break;
        }
      }
      Ok(Event::Eof) => break,
      Err(e) => return Err(e.into()),
      _ => {}
    }
    buf.clear();
  }
  Ok(offsets)
}

/// A `<Hotkeys>` container holds every hotkey bound to one entry.
///
/// This wrapper is the whole reason a parser has to know about it: CE never
/// writes a bare `<Hotkey>` under a `<CheatEntry>`, so a reader that only knows
/// the inner element falls through to the skip branch and every entry arrives
/// with no hotkey at all.  It is a list rather than a single optional because an
/// entry really can carry several.
fn parse_hotkeys(
  reader: &mut Reader<&[u8]>,
  buf: &mut Vec<u8>,
) -> Result<Vec<Hotkey>, Box<dyn std::error::Error>> {
  let mut hotkeys = Vec::new();
  loop {
    match reader.read_event_into(buf) {
      Ok(Event::Start(ref e)) => {
        let tag = String::from_utf8_lossy(e.name().as_ref()).to_string();
        if tag == "Hotkey" {
          // `parse_hotkey` consumes the matching `</Hotkey>`, so the cursor
          // lands on the next sibling rather than inside this one.
          hotkeys.push(parse_hotkey(reader, buf)?);
        } else {
          skip_to_end(reader, buf, &tag)?;
        }
      }
      Ok(Event::Empty(_)) => {
        // Self-closing element: carries no text content, so nothing to read.
      }
      Ok(Event::End(ref e)) => {
        let tag = String::from_utf8_lossy(e.name().as_ref()).to_string();
        if tag == "Hotkeys" {
          break;
        }
      }
      Ok(Event::Eof) => break,
      Err(e) => return Err(e.into()),
      _ => {}
    }
    buf.clear();
  }
  Ok(hotkeys)
}

fn parse_hotkey(
  reader: &mut Reader<&[u8]>,
  buf: &mut Vec<u8>,
) -> Result<Hotkey, Box<dyn std::error::Error>> {
  let mut action: Option<String> = None;
  let mut keys: Vec<String> = Vec::new();
  let mut description: Option<String> = None;
  let mut id: Option<String> = None;
  let mut value: Option<String> = None;

  loop {
    match reader.read_event_into(buf) {
      Ok(Event::Start(ref e)) => {
        let tag = String::from_utf8_lossy(e.name().as_ref()).to_string();
        match tag.as_str() {
          "Action" => {
            action = read_text_consuming_end(reader, buf)?;
          }
          "Keys" => {
            keys = parse_keys(reader, buf)?;
          }
          "Description" => {
            description = read_text_consuming_end(reader, buf)?;
          }
          "Value" => {
            value = read_text_consuming_end(reader, buf)?;
          }
          "ID" => {
            id = read_text_consuming_end(reader, buf)?;
          }
          _ => {
            skip_to_end(reader, buf, &tag)?;
          }
        }
      }
      Ok(Event::Empty(_)) => {
        // Self-closing element: carries no text content, so nothing to read.
      }
      Ok(Event::End(ref e)) => {
        let tag = String::from_utf8_lossy(e.name().as_ref()).to_string();
        if tag == "Hotkey" {
          break;
        }
      }
      Ok(Event::Eof) => break,
      Err(e) => return Err(e.into()),
      _ => {}
    }
    buf.clear();
  }

  Ok(Hotkey {
    action,
    keys,
    description,
    id,
    value,
  })
}

fn parse_keys(
  reader: &mut Reader<&[u8]>,
  buf: &mut Vec<u8>,
) -> Result<Vec<String>, Box<dyn std::error::Error>> {
  let mut keys = Vec::new();
  loop {
    match reader.read_event_into(buf) {
      Ok(Event::Start(ref e)) => {
        let tag = String::from_utf8_lossy(e.name().as_ref()).to_string();
        if tag == "Key" {
          if let Some(s) = read_text_consuming_end(reader, buf)? {
            keys.push(s);
          }
        } else {
          skip_to_end(reader, buf, &tag)?;
        }
      }
      Ok(Event::Empty(_)) => {
        // Self-closing element: carries no text content, so nothing to read.
      }
      Ok(Event::End(ref e)) => {
        let tag = String::from_utf8_lossy(e.name().as_ref()).to_string();
        if tag == "Keys" {
          break;
        }
      }
      Ok(Event::Eof) => break,
      Err(e) => return Err(e.into()),
      _ => {}
    }
    buf.clear();
  }
  Ok(keys)
}

fn parse_saved_locations(
  reader: &mut Reader<&[u8]>,
  buf: &mut Vec<u8>,
) -> Result<Vec<SavedLocation>, Box<dyn std::error::Error>> {
  let mut entries = Vec::new();
  loop {
    match reader.read_event_into(buf) {
      Ok(Event::Start(ref e)) => {
        let tag = String::from_utf8_lossy(e.name().as_ref()).to_string();
        if tag == "CodeEntry" {
          entries.push(parse_code_entry(reader, buf)?);
        } else {
          skip_to_end(reader, buf, &tag)?;
        }
      }
      Ok(Event::Empty(_)) => {
        // Self-closing element: carries no text content, so nothing to read.
      }
      Ok(Event::End(ref e)) => {
        let tag = String::from_utf8_lossy(e.name().as_ref()).to_string();
        if tag == "CheatCodes" {
          break;
        }
      }
      Ok(Event::Eof) => break,
      Err(e) => return Err(e.into()),
      _ => {}
    }
    buf.clear();
  }
  Ok(entries)
}

fn parse_code_entry(
  reader: &mut Reader<&[u8]>,
  buf: &mut Vec<u8>,
) -> Result<SavedLocation, Box<dyn std::error::Error>> {
  let mut description = String::new();
  let mut address_string = String::new();
  let mut before = Vec::new();
  let mut actual = Vec::new();
  let mut after = Vec::new();

  loop {
    match reader.read_event_into(buf) {
      Ok(Event::Start(ref e)) => {
        let tag = String::from_utf8_lossy(e.name().as_ref()).to_string();
        match tag.as_str() {
          "Description" => {
            description = read_text_consuming_end_or_empty(reader, buf)?;
          }
          "AddressString" => {
            address_string = read_text_consuming_end_or_empty(reader, buf)?;
          }
          "Before" => {
            before = read_text_lines(reader, buf)?;
          }
          "Actual" => {
            actual = read_text_lines(reader, buf)?;
          }
          "After" => {
            after = read_text_lines(reader, buf)?;
          }
          _ => {
            skip_to_end(reader, buf, &tag)?;
          }
        }
      }
      Ok(Event::Empty(_)) => {
        // Self-closing element: carries no text content, so nothing to read.
      }
      Ok(Event::End(ref e)) => {
        let tag = String::from_utf8_lossy(e.name().as_ref()).to_string();
        if tag == "CodeEntry" {
          break;
        }
      }
      Ok(Event::Eof) => break,
      Err(e) => return Err(e.into()),
      _ => {}
    }
    buf.clear();
  }

  Ok(SavedLocation {
    description,
    address_string,
    before,
    actual,
    after,
    version: 1,
    last_modified: String::new(),
    signature: String::new(),
  })
}

fn read_text_lines(
  reader: &mut Reader<&[u8]>,
  buf: &mut Vec<u8>,
) -> Result<Vec<String>, Box<dyn std::error::Error>> {
  let mut text = String::new();
  loop {
    match reader.read_event_into(buf) {
      Ok(Event::Text(ref e)) => {
        if let Ok(s) = e.unescape() {
          text.push_str(&s);
        }
      }
      Ok(Event::CData(ref e)) => {
        text.push_str(cdata_to_str(e));
      }
      Ok(Event::End(_)) => break,
      Err(e) => return Err(e.into()),
      _ => {}
    }
    buf.clear();
  }
  let lines: Vec<String> = text
    .lines()
    .map(|l| l.trim().to_string())
    .filter(|l| !l.is_empty())
    .collect();
  Ok(lines)
}

fn parse_structures(
  reader: &mut Reader<&[u8]>,
  buf: &mut Vec<u8>,
) -> Result<Vec<Structure>, Box<dyn std::error::Error>> {
  let mut structures = Vec::new();
  loop {
    match reader.read_event_into(buf) {
      Ok(Event::Start(ref e)) => {
        let tag = String::from_utf8_lossy(e.name().as_ref()).to_string();
        if tag == "Structure" {
          let name = e
            .attributes()
            .filter_map(|a| a.ok())
            .find(|a| a.key.as_ref().eq_ignore_ascii_case(b"name"))
            .and_then(|a| String::from_utf8(a.value.to_vec()).ok());
          structures.push(parse_structure(reader, buf, name)?);
        } else {
          skip_to_end(reader, buf, &tag)?;
        }
      }
      Ok(Event::Empty(ref e)) => {
        let tag = String::from_utf8_lossy(e.name().as_ref()).to_string();
        if tag == "Structure" {
          structures.push(Structure { name: None, elements: Vec::new() });
        }
      }
      Ok(Event::End(ref e)) => {
        let tag = String::from_utf8_lossy(e.name().as_ref()).to_string();
        if tag == "Structures" {
          break;
        }
      }
      Ok(Event::Eof) => break,
      Err(e) => return Err(e.into()),
      _ => {}
    }
    buf.clear();
  }
  Ok(structures)
}

fn parse_structure(
  reader: &mut Reader<&[u8]>,
  buf: &mut Vec<u8>,
  name: Option<String>,
) -> Result<Structure, Box<dyn std::error::Error>> {
  let mut elements = Vec::new();

  loop {
    match reader.read_event_into(buf) {
      Ok(Event::Start(ref e)) => {
        let tag = String::from_utf8_lossy(e.name().as_ref()).to_string();
        match tag.as_str() {
          "Elements" => {
            elements = parse_elements(reader, buf)?;
          }
          _ => {
            skip_to_end(reader, buf, &tag)?;
          }
        }
      }
      Ok(Event::Empty(_)) => {
        // Self-closing element: carries no text content, so nothing to read.
      }
      Ok(Event::End(ref e)) => {
        let tag = String::from_utf8_lossy(e.name().as_ref()).to_string();
        if tag == "Structure" {
          break;
        }
      }
      Ok(Event::Eof) => break,
      Err(e) => return Err(e.into()),
      _ => {}
    }
    buf.clear();
  }

  Ok(Structure { name, elements })
}

fn parse_elements(
  reader: &mut Reader<&[u8]>,
  buf: &mut Vec<u8>,
) -> Result<Vec<StructureElement>, Box<dyn std::error::Error>> {
  let mut elements = Vec::new();
  loop {
    match reader.read_event_into(buf) {
      Ok(Event::Start(ref e)) => {
        let tag = String::from_utf8_lossy(e.name().as_ref()).to_string();
        if tag == "Element" {
          elements.push(parse_element(reader, buf)?);
        } else {
          skip_to_end(reader, buf, &tag)?;
        }
      }
      Ok(Event::Empty(ref e)) => {
        let tag = String::from_utf8_lossy(e.name().as_ref()).to_string();
        if tag == "Element" {
          elements.push(StructureElement { structure: None });
        }
      }
      Ok(Event::End(ref e)) => {
        let tag = String::from_utf8_lossy(e.name().as_ref()).to_string();
        if tag == "Elements" {
          break;
        }
      }
      Ok(Event::Eof) => break,
      Err(e) => return Err(e.into()),
      _ => {}
    }
    buf.clear();
  }
  Ok(elements)
}

fn parse_element(
  reader: &mut Reader<&[u8]>,
  buf: &mut Vec<u8>,
) -> Result<StructureElement, Box<dyn std::error::Error>> {
  let mut nested_structure: Option<Box<Structure>> = None;

  loop {
    match reader.read_event_into(buf) {
      Ok(Event::Start(ref e)) => {
        let tag = String::from_utf8_lossy(e.name().as_ref()).to_string();
        if tag == "Structure" {
          let name = e
            .attributes()
            .filter_map(|a| a.ok())
            .find(|a| a.key.as_ref().eq_ignore_ascii_case(b"name"))
            .and_then(|a| String::from_utf8(a.value.to_vec()).ok());
          nested_structure = Some(Box::new(parse_structure(reader, buf, name)?));
        } else {
          skip_to_end(reader, buf, &tag)?;
        }
      }
      Ok(Event::End(ref e)) => {
        let tag = String::from_utf8_lossy(e.name().as_ref()).to_string();
        if tag == "Element" {
          break;
        }
      }
      Ok(Event::Eof) => break,
      Err(e) => return Err(e.into()),
      _ => {}
    }
    buf.clear();
  }

  Ok(StructureElement {
    structure: nested_structure,
  })
}

pub fn convert_ct_to_ron<P: AsRef<Path>>(path: P) -> Result<String, Box<dyn std::error::Error>> {
  let ct = CtFile::from_xml(path)?;
  ct.to_ron_string()
}
