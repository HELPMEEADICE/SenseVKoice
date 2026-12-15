use pyo3::{exceptions::PyRuntimeError, prelude::*};
use sensevkoice::{Recognizer, RecognizerConfig};

#[pyclass]
struct Engine(Recognizer);
#[pymethods]
impl Engine {
    #[new]
    fn new(model_dir: String) -> PyResult<Self> {
        Recognizer::new(RecognizerConfig::builder().model_dir(model_dir))
            .map(Self)
            .map_err(|e| PyRuntimeError::new_err(format!("{e:#}")))
    }
    fn transcribe(&self, py: Python<'_>, wav: String) -> PyResult<String> {
        let result = py
            .detach(|| self.0.transcribe_file(wav))
            .map_err(|e| PyRuntimeError::new_err(format!("{e:#}")))?;
        serde_json::to_string(&result).map_err(|e| PyRuntimeError::new_err(e.to_string()))
    }
}
#[pymodule]
fn sensevkoice_py(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Engine>()
}
