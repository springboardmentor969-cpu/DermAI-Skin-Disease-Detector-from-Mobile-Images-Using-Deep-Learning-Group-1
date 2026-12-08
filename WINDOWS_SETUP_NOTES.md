# DermAI Windows package notes

## Intended local environment
- Windows 11, Python 3.11, CMD
- SQLite (default); PostgreSQL driver omitted from the Windows requirements because it is not needed for local SQLite use
- Local server binds to 127.0.0.1 only

## Steps
1. Extract this ZIP to a writable folder, for example `D:\DermAI_Datasets\DermAI_Windows_Ready`.
2. Open that folder, type `cmd` in File Explorer address bar, press Enter.
3. Run `setup_windows.cmd`. This creates `.venv`, installs SQLAlchemy from source with its optional C extension disabled, installs the Windows requirements, and creates `.env`.
4. Run `verify_windows.cmd` to check imports and execute pytest.
5. Run `run_local.cmd`, then open http://127.0.0.1:8000. API docs: http://127.0.0.1:8000/api/docs.

## Device Guard / Application Control
This package does not turn off or bypass Windows security. If Windows blocks a Python package DLL, `.pyd`, or executable, stop and share the exact error with your IT/device administrator. A script cannot override an enforced Application Control policy.

## Model/training status
No trained weights or HAM10000 images are bundled. The built-in rules engine is a demonstration fallback, not a trained AI model and not suitable for diagnosis. Use the included Colab notebook to train EfficientNet on HAM10000. Training requires the dataset, Kaggle credentials (or manually supplied dataset), and a Colab GPU runtime. Download the generated `models.zip`, extract it into `models/`, then use Models → Rescan registry → Deploy.

## Security
Before first use, edit `.env` and set a unique `ADMIN_PASSWORD` and a long random `SECRET_KEY`. Do not expose the development server to a public network.
