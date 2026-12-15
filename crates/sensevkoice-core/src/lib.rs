#[derive(serde::Serialize, Clone, Copy, Debug, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Language {
    Auto,
    Zh,
    En,
    Ja,
    Ko,
    Yue,
}
#[derive(serde::Serialize, Clone, Copy, Debug, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Precision {
    Fp32,
    Fp16,
}
#[derive(serde::Serialize, Clone, Debug, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Device {
    Auto,
    Cpu,
    Vulkan(usize),
    Named(String),
}
pub struct Features {
    pub data: Vec<f32>,
    pub frames: usize,
}
pub struct Logits {
    pub data: Vec<f32>,
    pub frames: usize,
    pub vocab: usize,
}
#[derive(serde::Serialize, Debug)]
pub struct Decoded {
    pub text: String,
    pub language: Option<String>,
    pub emotion: Option<String>,
    pub events: Vec<String>,
    pub tokens: Vec<usize>,
}
