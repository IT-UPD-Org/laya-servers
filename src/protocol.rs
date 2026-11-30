//! Laya 0.4.16 text decision wire protocol.
use std::{collections::HashSet, fmt};

use serde_json::{Map, Value, json};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Choice,
    Score,
    Noul,
}

impl Kind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Choice => "choice",
            Self::Score => "score",
            Self::Noul => "noul",
        }
    }
    pub fn index(self) -> usize {
        match self {
            Self::Choice => 0,
            Self::Score => 1,
            Self::Noul => 2,
        }
    }
}

#[derive(Debug)]
pub struct Question {
    pub id: String,
    pub kind: Kind,
    pub instructions: String,
    pub labels: Vec<Value>,
    pub options: Vec<String>,
    pub legend: Map<String, Value>,
    pub option_order: Vec<usize>,
}

#[derive(Debug)]
pub struct PreparedRequest {
    pub states: Vec<Value>,
    pub questions: Vec<Question>,
    pub max_len: usize,
    pub head_max_len: usize,
    pub min_confidence: Option<Value>,
    pub batch_size: Option<usize>,
    pub sort_by_length: bool,
}

#[derive(Debug)]
pub struct ProtocolError {
    pub status: u16,
    pub detail: String,
    /// Seconds a client should wait before retrying (sent as `Retry-After` on 503).
    pub retry_after: Option<u64>,
}
impl ProtocolError {
    pub fn new(status: u16, detail: impl Into<String>) -> Self {
        Self {
            status,
            detail: detail.into(),
            retry_after: None,
        }
    }
    pub fn busy(detail: impl Into<String>, retry_after: u64) -> Self {
        Self {
            retry_after: Some(retry_after.max(1)),
            ..Self::new(503, detail)
        }
    }
}
impl fmt::Display for ProtocolError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.detail)
    }
}
impl std::error::Error for ProtocolError {}
type Result<T> = std::result::Result<T, ProtocolError>;

impl PreparedRequest {
    pub fn parse(
        body: Value,
        batch: bool,
        default_max_len: usize,
        default_head_max_len: usize,
        token_cap: usize,
    ) -> Result<Self> {
        let body = body
            .as_object()
            .ok_or_else(|| ProtocolError::new(400, "request body must be an object"))?;
        for key in [
            "hooks",
            "on_predict_start",
            "on_predict_end",
            "hooks_raise",
            "hooks_timeout",
            "assets",
            "diagnostics",
        ] {
            if body.get(key).is_some_and(|v| !v.is_null()) {
                return Err(ProtocolError::new(
                    422,
                    format!("{key} is not supported by this text-only ONNX server"),
                ));
            }
        }
        // Any model name is accepted; the loaded checkpoint answers every request.
        if body
            .get("model")
            .is_some_and(|v| !v.is_null() && !v.is_string())
        {
            return Err(ProtocolError::new(422, "model must be a string"));
        }
        for key in ["lang", "lang_guess"] {
            if body
                .get(key)
                .is_some_and(|v| !v.is_null() && !v.is_string())
            {
                return Err(ProtocolError::new(
                    422,
                    format!("{key} must be a language code string or null"),
                ));
            }
        }
        if body.get("task").is_some_and(|v| !v.is_null()) {
            return Err(ProtocolError::new(
                422,
                "task-based checkpoint routing is not supported; use multilingual",
            ));
        }
        let states = if batch {
            let states = body
                .get("states")
                .and_then(Value::as_array)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| ProtocolError::new(400, "states must be a non-empty array"))?;
            if states.len() > 64 {
                return Err(ProtocolError::new(413, "too many states (maximum 64)"));
            }
            states.clone()
        } else {
            vec![
                body.get("state")
                    .cloned()
                    .ok_or_else(|| ProtocolError::new(400, "state is required"))?,
            ]
        };
        for state in &states {
            if state.is_null() {
                return Err(ProtocolError::new(
                    400,
                    "state is required and cannot be null",
                ));
            }
            if render_text(state).chars().count() > 50_000 {
                return Err(ProtocolError::new(413, "state exceeds 50000 characters"));
            }
        }
        let questions = body
            .get("questions")
            .and_then(Value::as_object)
            .ok_or_else(|| ProtocolError::new(400, "questions must be an object"))?;
        if questions.len() > 64 {
            return Err(ProtocolError::new(413, "too many questions (maximum 64)"));
        }
        let questions = questions
            .iter()
            .map(|(id, q)| parse_question(id, q))
            .collect::<Result<Vec<_>>>()?;
        if questions.iter().map(|q| q.options.len()).sum::<usize>() > 512 {
            return Err(ProtocolError::new(
                413,
                "too many options across questions (maximum 512)",
            ));
        }
        let max_len = integer(body, "max_len", default_max_len, token_cap)?;
        let head_max_len = integer(body, "head_max_len", default_head_max_len, token_cap)?;
        let min_confidence = body.get("min_confidence").filter(|v| !v.is_null()).cloned();
        if let Some(threshold) = &min_confidence {
            validate_threshold(threshold)?;
        }
        let batch_size = body
            .get("batch_size")
            .filter(|v| !v.is_null())
            .map(|_| integer(body, "batch_size", 1, usize::MAX))
            .transpose()?;
        let sort_by_length = match body.get("sort_by_length") {
            None | Some(Value::Null) => false,
            Some(Value::Bool(b)) => *b,
            _ => return Err(ProtocolError::new(422, "sort_by_length must be boolean")),
        };
        Ok(Self {
            states,
            questions,
            max_len,
            head_max_len,
            min_confidence,
            batch_size,
            sort_by_length,
        })
    }
}

fn integer(body: &Map<String, Value>, key: &str, default: usize, cap: usize) -> Result<usize> {
    match body.get(key) {
        None | Some(Value::Null) => Ok(default.min(cap)),
        Some(v) => v
            .as_u64()
            .and_then(|n| usize::try_from(n).ok())
            .filter(|n| *n > 0 && *n <= cap)
            .ok_or_else(|| {
                ProtocolError::new(422, format!("{key} must be a positive integer <= {cap}"))
            }),
    }
}

fn parse_question(id: &str, raw: &Value) -> Result<Question> {
    let err = |message: &str| ProtocolError::new(422, format!("question {id:?}: {message}"));
    if id.trim().is_empty() {
        return Err(err("id must not be empty"));
    }
    let raw = raw
        .as_object()
        .ok_or_else(|| err("definition must be an object"))?;
    let kind = match raw.get("type").and_then(Value::as_str) {
        Some("choice") => Kind::Choice,
        Some("score") => Kind::Score,
        Some("noul") => Kind::Noul,
        _ => return Err(err("type must be choice, score or noul")),
    };
    let ins = raw
        .get("instructions")
        .ok_or_else(|| err("instructions are required"))?;
    match ins {
        Value::Null | Value::Bool(_) => {
            return Err(err("instructions must be text, object, array or number"));
        }
        Value::String(s) if s.trim().is_empty() => {
            return Err(err("instructions must not be empty"));
        }
        Value::Array(a) if a.is_empty() => return Err(err("instructions must not be empty")),
        Value::Object(a) if a.is_empty() => return Err(err("instructions must not be empty")),
        _ => {}
    }
    let mut labels = Vec::new();
    let mut options = Vec::new();
    let mut legend = Map::new();
    let crit = raw.get("criteria");
    match kind {
        Kind::Choice => {
            match crit {
                Some(Value::Object(c)) => {
                    for (label, description) in c {
                        labels.push(Value::String(label.clone()));
                        options.push(if description.is_null() || description == "" {
                            label.clone()
                        } else {
                            format!("{label}: {}", render_text(description))
                        });
                    }
                }
                Some(Value::Array(c)) => {
                    let mut keys = HashSet::new();
                    let mut numeric_keys = HashSet::new();
                    for label in c {
                        if label.is_null() || label.is_array() || label.is_object() {
                            return Err(err("choice labels must be non-null scalars"));
                        }
                        let key = label_key(label);
                        // Python regards True/1/1.0 as the same key. Refuse JSON-key collisions too.
                        let numeric = label
                            .as_f64()
                            .or_else(|| label.as_bool().map(|b| if b { 1.0 } else { 0.0 }));
                        if !keys.insert(key)
                            || numeric.is_some_and(|n| {
                                !numeric_keys.insert(if n == 0.0 { 0 } else { n.to_bits() })
                            })
                        {
                            return Err(err("choice labels must be unique"));
                        }
                        labels.push(label.clone());
                        options.push(match label {
                            Value::Bool(true) => "True".into(),
                            Value::Bool(false) => "False".into(),
                            _ => render_text(label),
                        });
                    }
                }
                _ => return Err(err("choice criteria must be an object or array of labels")),
            }
            if options.len() > 100 {
                return Err(ProtocolError::new(
                    413,
                    format!("question {id:?}: maximum 100 choices"),
                ));
            }
        }
        Kind::Score => {
            let c = crit
                .and_then(Value::as_array)
                .ok_or_else(|| err("score criteria must be an array"))?;
            if c.len() > 32 {
                return Err(ProtocolError::new(
                    413,
                    format!("question {id:?}: maximum 32 score levels"),
                ));
            }
            for (i, description) in c.iter().enumerate() {
                if description.is_null() {
                    return Err(err("score levels cannot be null"));
                }
                let text = render_text(description);
                labels.push(json!(i));
                options.push(format!("level {i}: {text}"));
                legend.insert(i.to_string(), Value::String(text));
            }
        }
        Kind::Noul => {
            let criteria = match crit {
                None | Some(Value::Null) => Map::new(),
                Some(Value::Object(c)) => {
                    let mut normalized = Map::new();
                    for (key, v) in c {
                        let key = key.to_lowercase();
                        if !matches!(key.as_str(), "true" | "false") {
                            return Err(err("noul criteria keys must be true/false"));
                        }
                        normalized.insert(key, v.clone());
                    }
                    normalized
                }
                _ => return Err(err("noul criteria must be an object")),
            };
            let mut wording = ["false".to_owned(), "true".to_owned()];
            if let Some(custom) = raw.get("labels") {
                let custom = custom
                    .as_object()
                    .filter(|m| m.len() == 2)
                    .ok_or_else(|| err("noul labels must map false/true to strings"))?;
                for (i, key) in ["false", "true"].iter().enumerate() {
                    wording[i] = custom
                        .get(*key)
                        .and_then(Value::as_str)
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .ok_or_else(|| err("noul labels must be non-empty strings"))?
                        .into();
                }
                if wording[0] == wording[1] {
                    return Err(err("noul labels must differ"));
                }
            }
            for (i, key) in ["false", "true"].iter().enumerate() {
                let fallback = if i == 0 {
                    "no, the statement does not hold"
                } else {
                    "yes, the statement holds"
                };
                let desc = criteria
                    .get(*key)
                    .filter(|v| !v.is_null() && *v != "")
                    .map(render_text)
                    .unwrap_or_else(|| fallback.into());
                labels.push(json!(key));
                options.push(format!("{}: {desc}", wording[i]));
            }
        }
    }
    if kind != Kind::Noul && raw.contains_key("labels") {
        return Err(err("labels is only supported for noul"));
    }
    if options.is_empty() {
        return Err(err("at least one option is required"));
    }
    let option_order = match raw.get("option_order") {
        None => (0..options.len()).collect(),
        Some(Value::Array(a)) => {
            let order = a
                .iter()
                .map(|v| {
                    v.as_u64()
                        .and_then(|n| usize::try_from(n).ok())
                        .ok_or_else(|| err("option_order must contain integers"))
                })
                .collect::<Result<Vec<_>>>()?;
            let mut sorted = order.clone();
            sorted.sort_unstable();
            if sorted != (0..options.len()).collect::<Vec<_>>() {
                return Err(err(
                    "option_order must be a permutation of the option indices",
                ));
            }
            order
        }
        _ => return Err(err("option_order must be an array")),
    };
    Ok(Question {
        id: id.into(),
        kind,
        instructions: render_text(ins),
        labels,
        options,
        legend,
        option_order,
    })
}

fn label_key(v: &Value) -> String {
    v.as_str()
        .map(str::to_owned)
        .unwrap_or_else(|| v.to_string())
}

/// Python json.dumps(ensure_ascii=False) separators, without changing spaces inside strings.
pub fn render_json(value: &Value) -> String {
    match value {
        Value::Array(a) => format!(
            "[{}]",
            a.iter().map(render_json).collect::<Vec<_>>().join(", ")
        ),
        Value::Object(m) => format!(
            "{{{}}}",
            m.iter()
                .map(|(k, v)| format!(
                    "{}: {}",
                    serde_json::to_string(k).expect("string JSON"),
                    render_json(v)
                ))
                .collect::<Vec<_>>()
                .join(", ")
        ),
        _ => value.to_string(),
    }
}
pub fn render_text(value: &Value) -> String {
    value
        .as_str()
        .map(str::to_owned)
        .unwrap_or_else(|| render_json(value))
}
pub fn temp_bucket(kind: Kind, k: usize) -> String {
    format!(
        "{}:{}",
        kind.as_str(),
        if k <= 2 {
            "2"
        } else if k <= 5 {
            "3-5"
        } else if k <= 10 {
            "6-10"
        } else {
            "11+"
        }
    )
}

fn validate_threshold(v: &Value) -> Result<()> {
    let valid_number = |v: &Value| {
        v.as_f64()
            .is_some_and(|n| n.is_finite() && (0.0..=1.0).contains(&n))
    };
    if let Value::Object(m) = v {
        if m.is_empty() {
            return Err(ProtocolError::new(
                422,
                "min_confidence map must not be empty",
            ));
        }
        for (key, value) in m {
            let valid_key = key == "default"
                || [Kind::Choice, Kind::Score, Kind::Noul]
                    .iter()
                    .any(|k| [2, 3, 6, 11].iter().any(|n| key == &temp_bucket(*k, *n)));
            if !valid_key || !valid_number(value) {
                return Err(ProtocolError::new(
                    422,
                    "invalid min_confidence bucket or value",
                ));
            }
        }
        Ok(())
    } else if valid_number(v) {
        Ok(())
    } else {
        Err(ProtocolError::new(
            422,
            "min_confidence must be a number in [0,1] or a bucket map",
        ))
    }
}

pub fn softmax(logits: &[f32], temperature: f64) -> Result<Vec<f64>> {
    if logits.is_empty()
        || logits.iter().any(|x| !x.is_finite())
        || !temperature.is_finite()
        || temperature <= 0.0
    {
        return Err(ProtocolError::new(500, "inference produced invalid logits"));
    }
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    let mut p: Vec<f64> = logits
        .iter()
        .map(|x| ((*x as f64 - max) / temperature).exp())
        .collect();
    let total: f64 = p.iter().sum();
    for x in &mut p {
        *x /= total;
    }
    Ok(p)
}
fn round4(n: f64) -> f64 {
    (n * 10000.0).round_ties_even() / 10000.0
}

pub fn decode_answer(
    q: &Question,
    slot_logits: &[f32],
    act_logits: &[f32],
    temperature: f64,
    min_confidence: Option<&Value>,
    strict: bool,
) -> Result<Value> {
    let k = q.options.len();
    if slot_logits.len() != k || act_logits.len() != 2 {
        return Err(ProtocolError::new(500, "inference output shape mismatch"));
    }
    let slots = softmax(slot_logits, temperature)?;
    let mut p = vec![0.0; k];
    for (slot, &canonical) in q.option_order.iter().enumerate() {
        p[canonical] = slots[slot];
    }
    let mode = (0..k)
        .max_by(|a, b| p[*a].total_cmp(&p[*b]).then_with(|| b.cmp(a)))
        .expect("validated options");
    let answer_confidence = round4(p[mode]);
    let entropy = -p.iter().map(|v| v * v.clamp(1e-12, 1.0).ln()).sum::<f64>();
    let confidence = if q.kind == Kind::Noul {
        answer_confidence
    } else if k < 2 {
        1.0
    } else {
        round4((1.0 - entropy / (k as f64).ln()).clamp(0.0, 1.0))
    };
    let probs: Map<String, Value> = p
        .iter()
        .enumerate()
        .map(|(i, v)| (label_key(&q.labels[i]), json!(round4(*v))))
        .collect();
    let mut out = Map::new();
    out.insert("type".into(), json!(q.kind.as_str()));
    match q.kind {
        Kind::Choice => {
            out.insert("choice".into(), q.labels[mode].clone());
            out.insert("probabilities".into(), Value::Object(probs));
            out.insert("confidence".into(), json!(confidence));
        }
        Kind::Score => {
            out.insert(
                "score".into(),
                json!(round4(
                    p.iter().enumerate().map(|(i, v)| i as f64 * v).sum()
                )),
            );
            out.insert("probabilities".into(), Value::Object(probs));
            out.insert("legend".into(), json!(q.legend));
            out.insert("confidence".into(), json!(confidence));
        }
        Kind::Noul => {
            out.insert("noul".into(), json!(round4(p[1])));
        }
    }
    if !strict {
        out.insert("confidence".into(), json!(confidence));
        out.insert("answer_confidence".into(), json!(answer_confidence));
        out.insert(
            "action".into(),
            json!({"act_probability": round4(softmax(act_logits,1.0)?[0])}),
        );
        if q.kind != Kind::Noul {
            let mut rounded: Vec<f64> = p.iter().map(|n| round4(*n)).collect();
            let sum: f64 = rounded.iter().sum();
            for n in &mut rounded {
                *n = if sum == 0.0 { 1.0 / k as f64 } else { *n / sum };
            }
            let jconf = if k == 1 {
                1.0
            } else if q.kind == Kind::Choice {
                (rounded.iter().copied().fold(0.0, f64::max) - 1.0 / k as f64)
                    / (1.0 - 1.0 / k as f64)
            } else {
                let mode = (0..k)
                    .max_by(|a, b| rounded[*a].total_cmp(&rounded[*b]).then_with(|| b.cmp(a)))
                    .expect("options");
                let spread: f64 = rounded
                    .iter()
                    .enumerate()
                    .map(|(i, v)| v * i.abs_diff(mode) as f64)
                    .sum();
                let center = (k - 1) as f64 / 2.0;
                let uniform = (0..k).map(|i| (i as f64 - center).abs()).sum::<f64>() / k as f64;
                (1.0 - spread / uniform).max(0.0)
            };
            out.insert("x_jev_confidence".into(), json!(round4(jconf)));
        }
        if let Some(thr) = min_confidence {
            let threshold = if let Value::Object(m) = thr {
                m.get(&temp_bucket(q.kind, k))
                    .or_else(|| m.get("default"))
                    .and_then(Value::as_f64)
                    .unwrap_or(0.0)
            } else {
                thr.as_f64().unwrap_or(0.0)
            };
            let low = answer_confidence < threshold;
            if low {
                out.insert("low_confidence".into(), json!(true));
            }
            out.insert(
                "abstention".into(),
                json!(if low { "abstained" } else { "passed" }),
            );
            out.insert("abstention_threshold".into(), json!(threshold));
        }
    }
    Ok(Value::Object(out))
}

#[cfg(test)]
mod tests {
    use super::*;
    fn parse(v: Value) -> Result<PreparedRequest> {
        PreparedRequest::parse(v, false, 1024, 256, 8192)
    }
    #[test]
    fn real_wire_and_order() {
        let r=parse(json!({"state":"xin chào", "questions":{"q":{"type":"choice","instructions":"Pick", "criteria":{"z":"last","a":"first"},"option_order":[1,0]}}})).unwrap();
        assert_eq!(r.questions[0].options, ["z: last", "a: first"]);
        let a = decode_answer(&r.questions[0], &[5.0, 0.0], &[0.0, 0.0], 1.0, None, false).unwrap();
        assert_eq!(a["choice"], "a");
        assert_eq!(a["probabilities"]["a"], 0.9933);
    }
    #[test]
    fn noul_and_strict() {
        let r =
            parse(json!({"state":"yes", "questions":{"q":{"type":"noul","instructions":"True?"}}}))
                .unwrap();
        let a = decode_answer(&r.questions[0], &[0.0, 2.0], &[1.0, 0.0], 1.0, None, true).unwrap();
        assert_eq!(a, json!({"type":"noul","noul":0.8808}));
    }
    #[test]
    fn uniform_entropy_score_and_gate() {
        let r=parse(json!({"state":{},"questions":{"q":{"type":"score","instructions":"Rate","criteria":["low",{"v":"中"},"high"]}}})).unwrap();
        let a = decode_answer(
            &r.questions[0],
            &[0.0, 0.0, 0.0],
            &[0.0, 0.0],
            1.0,
            Some(&json!(0.9)),
            false,
        )
        .unwrap();
        assert_eq!(a["score"], 1.0);
        assert_eq!(a["confidence"], 0.0);
        assert_eq!(a["legend"]["1"], "{\"v\": \"中\"}");
        assert_eq!(a["abstention"], "abstained");
    }
    #[test]
    fn serialization() {
        assert_eq!(
            render_json(&json!({"a":["Việt  Nam",2,true]})),
            "{\"a\": [\"Việt  Nam\", 2, true]}"
        );
    }
    #[test]
    fn validation() {
        assert!(parse(json!({"questions":{}})).is_err());
        assert!(parse(json!({"state":null,"questions":{}})).is_err());
        assert!(parse(json!({"state":"x","questions":{},"max_len":true})).is_err());
        assert!(parse(json!({"state":"x","questions":{},"model":"english"})).is_ok());
        assert!(parse(json!({"state":"x","questions":{},"model":1})).is_err());
        assert!(parse(json!({"state":"x","questions":{},"min_confidence":{"typo":0.5}})).is_err());
        assert_eq!(
            parse(json!({"state":"x","questions":{}}))
                .unwrap()
                .questions
                .len(),
            0
        );
    }
}
