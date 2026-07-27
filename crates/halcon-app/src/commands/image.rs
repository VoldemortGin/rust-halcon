use tauri::State;

use crate::{AppResult, AppState, image_transfer};

#[derive(serde::Serialize)]
pub struct ImageInfo {
    pub width: u32,
    pub height: u32,
    pub format: String,
    pub data_url: String,
}

#[tauri::command]
pub async fn open_image(state: State<'_, AppState>, path: String) -> AppResult<ImageInfo> {
    let img = halcon_io::read_image(&path)?;
    let data_url = image_transfer::himage_to_data_url(&img)?;
    let info = ImageInfo {
        width: img.width(),
        height: img.height(),
        format: format!("{:?}", img.format()),
        data_url,
    };
    *state.current_image.lock().unwrap() = Some(img);
    *state.current_image_path.lock().unwrap() = Some(path.clone());
    Ok(info)
}

#[tauri::command]
pub async fn get_display_image(state: State<'_, AppState>) -> AppResult<Option<String>> {
    let guard = state.current_image.lock().unwrap();
    match guard.as_ref() {
        Some(img) => Ok(Some(image_transfer::himage_to_data_url(img)?)),
        None => Ok(None),
    }
}
