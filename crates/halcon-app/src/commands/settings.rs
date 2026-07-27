use serde::Serialize;
use tauri::State;

use crate::{error::AppError, project::ProjectFile, AppResult, AppState};

#[derive(Serialize)]
pub struct ProjectInfo {
    pub name: String,
    pub image_path: Option<String>,
    pub pipeline_json: String,
}

#[tauri::command]
pub async fn save_project(state: State<'_, AppState>, path: String) -> AppResult<()> {
    let settings = state.settings.lock().unwrap().clone();
    let pipeline = state.pipeline.lock().unwrap();
    let pipeline_json = pipeline
        .to_json()
        .map_err(|e| AppError::Internal(e.to_string()))?;

    let image_path = state.current_image_path.lock().unwrap().clone();

    let project = ProjectFile {
        name: settings.project_name.clone(),
        image_path,
        pipeline_json,
    };

    let json =
        serde_json::to_string_pretty(&project).map_err(|e| AppError::Internal(e.to_string()))?;
    std::fs::write(&path, json)?;
    Ok(())
}

#[tauri::command]
pub async fn load_project(state: State<'_, AppState>, path: String) -> AppResult<ProjectInfo> {
    let json = std::fs::read_to_string(&path)?;
    let project: ProjectFile =
        serde_json::from_str(&json).map_err(|e| AppError::Internal(e.to_string()))?;

    // Update pipeline
    {
        let mut pipeline = state.pipeline.lock().unwrap();
        *pipeline = halcon_pipeline::Pipeline::from_json(&project.pipeline_json)
            .map_err(|e| AppError::Internal(e.to_string()))?;
    }

    // Update settings
    {
        let mut settings = state.settings.lock().unwrap();
        settings.project_name = project.name.clone();
    }

    // If image path exists, try to load it
    if let Some(ref img_path) = project.image_path {
        if std::path::Path::new(img_path).exists() {
            let img = halcon_io::read_image(img_path)?;
            *state.current_image.lock().unwrap() = Some(img);
            *state.current_image_path.lock().unwrap() = Some(img_path.clone());
        }
    }

    Ok(ProjectInfo {
        name: project.name,
        image_path: project.image_path,
        pipeline_json: project.pipeline_json,
    })
}

#[tauri::command]
pub async fn get_project_name(state: State<'_, AppState>) -> AppResult<String> {
    Ok(state.settings.lock().unwrap().project_name.clone())
}

#[tauri::command]
pub async fn set_project_name(state: State<'_, AppState>, name: String) -> AppResult<()> {
    state.settings.lock().unwrap().project_name = name;
    Ok(())
}
