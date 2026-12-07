# MycelScan — web application

Built to the interface design in section 4.3 of the report.

Upload an executable, watch it rendered as a grayscale image, and get a
Malware / Benign verdict. Every scan is recorded in a local database.

The application never executes an uploaded file and never writes its
contents to disk. The bytes are read into memory, turned into pixel
values, and discarded when the response is sent. Only the file's
metadata, a 96-pixel thumbnail of the byte image, and the verdict are
stored.

## Screens

    Scan a file      dropzone, how it works, recent scans
    Scanning file    live progress with real timings and the byte image
    Scan result      verdict banner, what the model saw, file details
    Scan history     statistics, filters, search, thumbnails
    Analyst sign in  email and password
    Train model      dataset check and settings (launching a run: see below)
    Evaluate model   confusion matrix and metrics, run on demand

## Running it

    venv\Scripts\activate
    pip install flask
    python app.py

Then open http://127.0.0.1:5000

Analyst sign in:  analyst@mycelscan.local  /  mycelscan
Change this by editing the seed in database.py before the first run, or
by deleting mycelscan.db and restarting.

## Folder layout

    mycelscan/
      app.py
      database.py
      templates/   base, _logo, scan, history, signin, train, evaluate
      static/css/style.css
      static/js/app.js
      models/mycelscan_resnet18.pth   trained weights (made by Train.py)
      data_small/                     used by Evaluate model
      mycelscan.db                    created automatically on first run

## What is not finished

Launching a training run from the Train model screen is not wired up.
The dataset check and the settings form work; the run panel says so.
Train from the terminal with `python Train.py`, then record the new
version on the Evaluate model page.

## Database

Implements the six entities from section 4.2. These columns are NOT in
the data dictionary but are required by the 4.3 screens, and should be
added to section 4.2.2:

    CyberAnalyst.email, .passwordHash      Analyst sign in
    MLModel.analystID                      "trains" in the ER diagram
    MLModel.architecture                   sidebar model pill
    MLModel.precisionScore, .recallScore,
            .f1Score, .trainedOn,
            .sampleCount, .status          Evaluate model screen
    Dataset.modelID                        "used by" in the ER diagram
    Dataset.path, .sampleCount, .kind      Train model screen
    EXEFile.sha256                         file details and history search
    EXEFile.fileType                       "PE32 Windows executable"
    EXEFile.thumbnail                      history row previews
    ScanResult.confidence                  CONFIDENCE column and banner
    ScanResult.durationMs                  scan time and the average
    ScanResult.imageWidth, .imageHeight    "Full image  512 x 417"

To start over, delete mycelscan.db and restart.

## The logo

templates/_logo.html holds a drawn placeholder mark. Replace its
contents with your own artwork if you have the original file.
