use std::sync::Mutex;

use halcon_core::HImage;
use halcon_pipeline::Pipeline;
use serde::{Deserialize, Serialize};

#[derive(Default, Serialize, Deserialize, Clone)]
pub struct AppSettings {
    pub project_name: String,
}

pub struct AppState {
    pub current_image: Mutex<Option<HImage>>,
    pub current_image_path: Mutex<Option<String>>,
    pub pipeline: Mutex<Pipeline>,
    pub settings: Mutex<AppSettings>,
}

impl AppState {
    pub fn new() -> Self {
        Self {
            current_image: Mutex::new(None),
            current_image_path: Mutex::new(None),
            pipeline: Mutex::new(Pipeline::new()),
            settings: Mutex::new(AppSettings {
                project_name: "Untitled".into(),
            }),
        }
    }
}
