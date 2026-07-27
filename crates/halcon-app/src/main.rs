#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

fn main() {
    tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .plugin(tauri_plugin_shell::init())
        .manage(halcon_app_lib::AppState::new())
        .invoke_handler(tauri::generate_handler![
            halcon_app_lib::commands::image::open_image,
            halcon_app_lib::commands::image::get_display_image,
            halcon_app_lib::commands::pipeline::get_pipeline,
            halcon_app_lib::commands::pipeline::add_pipeline_step,
            halcon_app_lib::commands::pipeline::remove_pipeline_step,
            halcon_app_lib::commands::pipeline::execute_pipeline,
            halcon_app_lib::commands::pipeline::get_available_operations,
            halcon_app_lib::commands::pipeline::update_step_params,
            halcon_app_lib::commands::settings::save_project,
            halcon_app_lib::commands::settings::load_project,
            halcon_app_lib::commands::settings::get_project_name,
            halcon_app_lib::commands::settings::set_project_name,
            halcon_app_lib::commands::system::get_system_info,
        ])
        .run(tauri::generate_context!())
        .expect("error while running tauri application");
}
