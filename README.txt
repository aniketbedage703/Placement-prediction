COLLEGE STUDENT PLACEMENT PREDICTION

This package keeps the existing Streamlit interface and Random Forest training logic.
The only deployment-related corrections are:
- The training script is train.py (not train_model.py).
- The Streamlit app is app.py (copied without changing its code from app(1).py).

FILES
- app.py: Streamlit application
- train.py: model training script
- college_student_placement_dataset.csv: training dataset
- requirements.txt: Python dependencies
- Dockerfile: Docker build and start instructions
- .dockerignore: files excluded from Docker build

RUN LOCALLY WITHOUT DOCKER
1. Open PowerShell in this project folder.
2. Run: python -m pip install -r requirements.txt
3. Run: python train.py
4. Run: streamlit run app.py
5. Open http://localhost:8501

RUN WITH DOCKER
1. Start Docker Desktop and wait until its engine is running.
2. Open PowerShell in this project folder.
3. Run: docker build -t college-placement .
4. Run: docker run -p 8501:8501 college-placement
5. Open http://localhost:8501

IMPORTANT
- Do not type RUN python train.py in PowerShell. RUN is an instruction inside the Dockerfile.
- If Docker Desktop is not running, docker build/run will fail to connect to the Docker engine.
- For Render, use the Docker runtime and the Dockerfile at the project root. The model is trained during image build.
