# AquaVision AI: Camera-Based Water Clarity Intelligence and Treatment Planning (Django)

Complete Django conversion of **AquaVision AI** combining camera/webcam water image analysis, RandomForest ML prediction, IoT sensor telemetry (Turbidity, pH, TDS, Temperature), Leaflet/OpenStreetMap GPS mapping, treatment planning, and Django authentication + admin management.

## Project Structure

```
AquaVision_Django/
├── manage.py
├── requirements.txt
├── README.md
├── config/
│   ├── __init__.py
│   ├── settings.py
│   ├── urls.py
│   ├── asgi.py
│   └── wsgi.py
├── water_quality/
│   ├── __init__.py
│   ├── admin.py
│   ├── apps.py
│   ├── forms.py
│   ├── ml_prediction.py
│   ├── models.py
│   ├── services.py
│   ├── tests.py
│   ├── urls.py
│   ├── views.py
│   ├── management/commands/seed_data.py
│   └── migrations/
├── templates/
│   ├── base.html
│   ├── home.html
│   ├── about.html
│   ├── login.html
│   ├── signup.html
│   ├── admin_login.html
│   ├── admin_dashboard.html
│   ├── user_dashboard.html
│   ├── prediction.html
│   ├── prediction_result.html
│   ├── mapping.html
│   ├── history.html
│   └── visualization.html
├── static/
│   ├── css/style.css
│   ├── js/main.js
│   ├── images/
│   └── plots/
├── media/
│   └── captured_images/
├── dataset/
│   ├── cloud_water_dataset.csv
│   └── sample_iot_sensor_dataset.csv
└── ml_models/
    └── clarity_model.pkl
```

## Windows CMD Setup & Execution Instructions

1. Extract `AquaVision_Django_Converted.zip` and open **Command Prompt (CMD)** inside the `AquaVision_Django` folder:
   ```cmd
   cd AquaVision_Django
   ```
2. Create and activate a virtual environment (Python 3.9.7 recommended):
   ```cmd
   python -m venv venv
   venv\Scripts\activate
   ```
3. Install dependencies:
   ```cmd
   pip install -r requirements.txt
   ```
4. Run database migrations (automatically creates SQLite database, seeds default admin user, trained ML model, and 16 reference locations):
   ```cmd
   python manage.py makemigrations
   python manage.py migrate
   ```
5. Start the Django development server:
   ```cmd
   python manage.py runserver
   ```
6. Open in your browser:
   - Home Page: `http://127.0.0.1:8000/`
   - User Login / Signup: `http://127.0.0.1:8000/login/` | `http://127.0.0.1:8000/signup/`
   - Admin Dashboard Login: `http://127.0.0.1:8000/admin/login/` (Default: `admin` / `admin123`)
   - Django Admin Panel: `http://127.0.0.1:8000/admin/` (Default: `admin` / `admin123`)

## VS Code Setup Instructions

1. Open the extracted `AquaVision_Django` folder in **VS Code** (`File -> Open Folder...`).
2. Open the integrated terminal (`Ctrl + ~`) and select **Command Prompt** (`cmd`).
3. Select the Python interpreter (`Ctrl + Shift + P` -> `Python: Select Interpreter` -> choose `venv\Scripts\python.exe`).
4. Run:
   ```cmd
   python manage.py migrate
   python manage.py runserver
   ```

## Android IP Webcam Setup

The authenticated user dashboard has a **Live IP Webcam** panel. It polls short-lived JPEG frame requests from a background OpenCV reader thread; Django request workers do not hold an infinite streaming response. Only one phone camera stream is opened per Django process. Camera IPs are restricted to private IPv4 networks, and the stream endpoint is fixed to `/video`.

1. In the IP Webcam Android app, start its server and note the displayed IP address and port (normally `8080`). Keep the phone and laptop on the same Wi-Fi network.
2. Install project dependencies, including the headless OpenCV package:
   ```cmd
   cd C:\AquaVision_AI_Converted\AquaVision_Django
   venv\Scripts\activate
   pip install -r requirements.txt
   ```
3. Start Django and sign in:
   ```cmd
   python manage.py runserver
   ```
4. Open **User Dashboard** in the browser, enter the phone's private IP address and port, then select **Start Camera**. The app connects to `http://<phone-ip>:<port>/video`.
5. Select **Capture Water Image** to save a JPEG to `media\captured_images`. Fill in the sample metadata/sensor values and select **Predict Water Clarity & Save to History**. The existing prediction service evaluates the captured image, saves the prediction and confidence in SQLite, and the saved image appears in Prediction History. Select **Stop Camera** when finished.

If connection fails, confirm that IP Webcam is actively streaming, the IP/port match the app, both devices share the same local network, and Windows Firewall allows Django/OpenCV on the private network. The browser only connects to Django; Django connects to the phone over the LAN.

### Existing model and class scope

The repository currently ships `ml_models\clarity_model.pkl`, a scikit-learn RandomForest model with a binary safe/unsafe output, and its existing prediction pipeline reports **Clear**, **Moderate**, or **Dirty / Turbid**. It does not contain a CNN model or a five-class model. IP Webcam uses the existing image analysis, RandomForest, confidence, treatment, and `WaterPrediction` history flow without generating replacement predictions or changing those labels. A CNN/five-class integration would require the intended trained model and its class mapping to be added to the project.

## Default Credentials & IoT API

- **Admin Username / Password:** `admin` / `admin123` (can also create additional superusers via `python manage.py createsuperuser`)
- **IoT Ingestion Endpoint:** `POST /api/iot/ingest/`
  - Header: `X-API-KEY: WC_IOT_KEY_2026_SECURE`
  - JSON Payload:
    ```json
    {
      "Water_Turbidity_NTU": 2.4,
      "Water_pH": 7.3,
      "TDS_mg_L": 260,
      "Water_Temperature_C": 27.5,
      "location_name": "IOT Node 1",
      "Latitude": 16.0850,
      "Longitude": 80.1650
    }
    ```

## Verification Commands

```cmd
python manage.py check
python manage.py test
```
