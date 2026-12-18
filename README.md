# HouseTune Reproduction

## AI-Based Floor Plan Generation Using LLMs and Diffusion Models

### Overview

HouseTune Reproduction is an AI-based residential floor-plan generation project inspired by the research paper *Two-Stage Floorplan Generation with LLM Assistance*.

The project combines Large Language Models (LLMs) and Conditional Diffusion Models to generate residential floor plans from natural-language descriptions.

The system uses an LLM to understand floor-plan requirements and convert them into a structured JSON layout. A conditional diffusion model then learns to generate floor-plan images and their corresponding room layouts.

### Project Workflow

The project follows a two-stage generation process:

**Stage 1: LLM-Based Layout Initialization**
1. Input a residential floor-plan image or natural-language description.
2. Use Groq's vision-capable LLM to analyze and describe floor plans.
3. Convert descriptions into structured JSON layouts.
4. Store the initial layouts for model training and generation.

**Stage 2: Conditional Diffusion-Based Generation**
1. Prepare paired floor-plan images and JSON layouts.
2. Train a conditional diffusion model on image and layout data.
3. Learn the relationship between room arrangements and floor-plan images.
4. Generate floor-plan images and corresponding layouts from user requirements.

### Technologies Used

- **Python** – Main programming language.
- **PyTorch** – Deep learning and diffusion model implementation.
- **Groq API** – LLM-based floor-plan understanding and JSON generation.
- **Pillow (PIL)** – Image processing.
- **NumPy** – Numerical operations.
- **JSON** – Structured floor-plan representation.
- **Git & GitHub** – Version control and project management.

### Project Structure

```text
HouseTune_Reproduction/
│
├── data/
│   ├── rplan/
│   │   └── images/
│   │
│   └── processed/
│       ├── descriptions/
│       ├── initial_layouts/
│       ├── ground_truth/
│       └── paired_data/
│
├── outputs/
│   ├── descriptions/
│   ├── layouts/
│   ├── generated/
│   └── checkpoints/
│
├── src/
│   ├── dataset.py
│   ├── image_description.py
│   ├── description_to_json.py
│   ├── preprocessing.py
│   ├── pair_dataset.py
│   ├── model.py
│   ├── diffusion.py
│   ├── train.py
│   ├── generate.py
│   ├── test.py
│   └── evaluate.py
│
├── config.py
├── main.py
├── .env
├── .gitignore
└── README.md
```

### Installation

**1. Clone the repository**

```bash
git clone https://github.com/ihsanmohmand/HouseTune_Reproduction.git
```

**2. Navigate into the project**

```bash
cd HouseTune_Reproduction
```

**3. Install dependencies**

```bash
pip install torch torchvision pillow numpy groq python-dotenv
```

**4. Configure the Groq API key**

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_groq_api_key
```

### Running the Project

**Inspect the dataset**

```bash
python -m src.dataset
```

**Train the diffusion model**

```bash
python -m src.train
```

**Generate a floor plan**

```bash
python -m src.generate
```

### Dataset

The project uses the RPLAN floor-plan dataset.

Training samples consist of paired data:

- Floor-plan images.
- Corresponding structured JSON room layouts.

Each paired sample provides the image and layout information needed to train the joint generation model.

### Model Architecture

The project uses a conditional diffusion approach to learn floor-plan image and layout generation.

- **LLM:** Understands natural-language requirements and produces structured layouts.
- **Diffusion Model:** Learns patterns from paired image and layout data.
- **Model Checkpoint:** `conditional_diffusion.pth` stores the trained model parameters.

### Project Objectives

1. Generate residential floor plans from natural-language descriptions.
2. Convert unstructured descriptions into structured JSON layouts.
3. Learn relationships between room arrangements and floor-plan images.
4. Explore the combination of LLMs and diffusion models for architectural design.

### Project Status

This project is currently under development as a reproduction and implementation of the HouseTune research approach.

