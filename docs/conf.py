project = "lisa-noise"
copyright = "2026, Charlie Hoy"
author = "Charlie Hoy"
release = "0.0.1"

exclude_patterns = ["_build", "**.ipynb_checkpoints"]

extensions = ["myst_nb", "autoapi.extension"]
nb_execution_mode = "off"

autoapi_dirs = ["../lisa_noise"]
autoapi_type = "python"
autoapi_options = [
    "members",
    "undoc-members",
    "show-inheritance",
    "show-module-summary",
]
autoapi_own_page_level = "module"
html_theme = "furo"
