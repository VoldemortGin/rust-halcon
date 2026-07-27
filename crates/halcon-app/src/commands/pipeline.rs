use serde::Serialize;
use tauri::State;
use uuid::Uuid;

use halcon_pipeline::{Operation, Pipeline, PipelineStep, PipelineValue};

use crate::{AppResult, AppState, error::AppError, image_transfer};

#[derive(Serialize)]
pub struct StepInfo {
    pub id: String,
    pub op: String,
    pub params: serde_json::Value,
}

#[derive(Serialize)]
pub struct StepResultInfo {
    pub step_id: String,
    pub duration_ms: f64,
    pub output_type: String,
    pub output_preview: Option<String>,
}

#[derive(Serialize)]
pub struct PipelineInfo {
    pub steps: Vec<StepInfo>,
}

#[derive(Serialize)]
pub struct ExecuteResult {
    pub results: Vec<StepResultInfo>,
    pub total_duration_ms: f64,
    pub final_image: Option<String>,
}

#[tauri::command]
pub async fn get_pipeline(state: State<'_, AppState>) -> AppResult<PipelineInfo> {
    let pipeline = state.pipeline.lock().unwrap();
    let steps = pipeline
        .steps()
        .iter()
        .map(|s| StepInfo {
            id: s.id.clone(),
            op: format!("{:?}", s.op),
            params: s.params.clone(),
        })
        .collect();
    Ok(PipelineInfo { steps })
}

#[tauri::command]
pub async fn add_pipeline_step(
    state: State<'_, AppState>,
    op: String,
    params: serde_json::Value,
) -> AppResult<StepInfo> {
    let operation = parse_operation(&op)?;
    let id = Uuid::new_v4().to_string();
    let step = PipelineStep {
        id: id.clone(),
        op: operation,
        params: params.clone(),
    };
    state.pipeline.lock().unwrap().add_step(step);
    Ok(StepInfo { id, op, params })
}

#[tauri::command]
pub async fn remove_pipeline_step(
    state: State<'_, AppState>,
    step_id: String,
) -> AppResult<()> {
    let mut pipeline = state.pipeline.lock().unwrap();
    let json = pipeline
        .to_json()
        .map_err(|e| AppError::Internal(e.to_string()))?;
    let mut raw: serde_json::Value =
        serde_json::from_str(&json).map_err(|e| AppError::Internal(e.to_string()))?;
    if let Some(steps) = raw.get_mut("steps").and_then(|s| s.as_array_mut()) {
        steps.retain(|s| s.get("id").and_then(|id| id.as_str()) != Some(&step_id));
    }
    let new_json =
        serde_json::to_string(&raw).map_err(|e| AppError::Internal(e.to_string()))?;
    *pipeline =
        Pipeline::from_json(&new_json).map_err(|e| AppError::Internal(e.to_string()))?;
    Ok(())
}

#[tauri::command]
pub async fn execute_pipeline(state: State<'_, AppState>) -> AppResult<ExecuteResult> {
    let image = {
        let guard = state.current_image.lock().unwrap();
        guard
            .clone()
            .ok_or_else(|| AppError::Internal("No image loaded".into()))?
    };

    let pipeline = state.pipeline.lock().unwrap().clone();

    let input = PipelineValue::Image(image);
    let step_results = pipeline
        .execute(input)
        .map_err(|e| AppError::Halcon(e.to_string()))?;

    let total_duration_ms: f64 = step_results.iter().map(|r| r.duration_ms).sum();

    let mut final_image = None;
    let mut results = Vec::new();

    for r in &step_results {
        let output_type = match &r.output {
            PipelineValue::Image(_) => "Image",
            PipelineValue::Region(_) => "Region",
            PipelineValue::Regions(_) => "Regions",
            PipelineValue::Number(_) => "Number",
            PipelineValue::Text(_) => "Text",
        }
        .to_string();

        let output_preview = if let PipelineValue::Image(img) = &r.output {
            Some(image_transfer::himage_to_data_url(img)?)
        } else {
            None
        };

        results.push(StepResultInfo {
            step_id: r.step_id.clone(),
            duration_ms: r.duration_ms,
            output_type,
            output_preview: output_preview.clone(),
        });

        if output_preview.is_some() {
            final_image = output_preview;
        }
    }

    Ok(ExecuteResult {
        results,
        total_duration_ms,
        final_image,
    })
}

#[tauri::command]
pub async fn get_available_operations() -> AppResult<Vec<String>> {
    Ok(vec![
        "ReadImage".into(),
        "WriteImage".into(),
        "GaussianBlur".into(),
        "MedianBlur".into(),
        "MeanBlur".into(),
        "Threshold".into(),
        "OtsuThreshold".into(),
        "AdaptiveThreshold".into(),
        "Dilate".into(),
        "Erode".into(),
        "Opening".into(),
        "Closing".into(),
        "Canny".into(),
        "Sobel".into(),
        "Connection".into(),
        "SelectShape".into(),
        "RgbToGray".into(),
        "EqualizeHist".into(),
        "InvertImage".into(),
        "ScaleImage".into(),
    ])
}

#[tauri::command]
pub async fn update_step_params(
    state: State<'_, AppState>,
    step_id: String,
    params: serde_json::Value,
) -> AppResult<()> {
    let mut pipeline = state.pipeline.lock().unwrap();
    let json = pipeline
        .to_json()
        .map_err(|e| AppError::Internal(e.to_string()))?;
    let mut raw: serde_json::Value =
        serde_json::from_str(&json).map_err(|e| AppError::Internal(e.to_string()))?;

    if let Some(steps) = raw.get_mut("steps").and_then(|s| s.as_array_mut()) {
        for step in steps.iter_mut() {
            if step.get("id").and_then(|id| id.as_str()) == Some(&step_id) {
                if let Some(existing_params) = step.get_mut("params") {
                    if let (Some(existing_obj), Some(new_obj)) =
                        (existing_params.as_object_mut(), params.as_object())
                    {
                        for (k, v) in new_obj {
                            existing_obj.insert(k.clone(), v.clone());
                        }
                    } else {
                        *existing_params = params.clone();
                    }
                }
                break;
            }
        }
    }

    let new_json =
        serde_json::to_string(&raw).map_err(|e| AppError::Internal(e.to_string()))?;
    *pipeline =
        Pipeline::from_json(&new_json).map_err(|e| AppError::Internal(e.to_string()))?;
    Ok(())
}

fn parse_operation(op: &str) -> AppResult<Operation> {
    match op {
        "ReadImage" => Ok(Operation::ReadImage),
        "WriteImage" => Ok(Operation::WriteImage),
        "GaussianBlur" => Ok(Operation::GaussianBlur),
        "MedianBlur" => Ok(Operation::MedianBlur),
        "MeanBlur" => Ok(Operation::MeanBlur),
        "Threshold" => Ok(Operation::Threshold),
        "OtsuThreshold" => Ok(Operation::OtsuThreshold),
        "AdaptiveThreshold" => Ok(Operation::AdaptiveThreshold),
        "Dilate" => Ok(Operation::Dilate),
        "Erode" => Ok(Operation::Erode),
        "Opening" => Ok(Operation::Opening),
        "Closing" => Ok(Operation::Closing),
        "Canny" => Ok(Operation::Canny),
        "Sobel" => Ok(Operation::Sobel),
        "Connection" => Ok(Operation::Connection),
        "SelectShape" => Ok(Operation::SelectShape),
        "RgbToGray" => Ok(Operation::RgbToGray),
        "EqualizeHist" => Ok(Operation::EqualizeHist),
        "InvertImage" => Ok(Operation::InvertImage),
        "ScaleImage" => Ok(Operation::ScaleImage),
        other => Err(AppError::Internal(format!("Unknown operation: {other}"))),
    }
}
