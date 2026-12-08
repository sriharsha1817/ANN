# Artificial Neural Networks (ANN) with PyTorch

This project demonstrates building and training Artificial Neural Networks using PyTorch for two fundamental ML tasks: **classification** and **regression**.

---

## Project Structure

```
ANN/
├── ANN_Classification (1).ipynb   # ANN for multi-class classification (Date Fruit)
├── ANN_Regression (1).ipynb       # ANN for regression (Power Plant Energy Output)
└── powerplant_data.csv            # Dataset for regression task
```

---

## Notebooks

### 1. ANN Classification — Date Fruit Dataset

**Goal:** Classify date fruits into 7 varieties based on morphological and color features.

**Dataset:** `DateFruit_Dataset.csv`
- 898 samples, 34 features, 1 target class
- Classes: `BERHI`, `DEGLET`, `DOKOL`, `IRAQI`, `ROTANA`, `SAFAVI`, `SOGAY`
- Features include: area, perimeter, axis dimensions, eccentricity, solidity, color statistics (kurtosis, entropy, Daubechies wavelet coefficients), etc.

**Pipeline:**
1. Load and explore data
2. Encode labels with `LabelEncoder`
3. Split into train/test (80/20)
4. Normalize features with `StandardScaler`
5. Convert to PyTorch tensors and create `DataLoader` (batch size = 32)
6. Build and train ANN for 100 epochs
7. Evaluate accuracy on test set

**Model Architecture:**
```
Input (34) → Linear → ReLU → Linear(64) → ReLU → Linear(64) → Output(7)
```

**Loss & Optimizer:** `CrossEntropyLoss` + `Adam`

**Result:** ~93.9% test accuracy

---

### 2. ANN Regression — Power Plant Energy Output

**Goal:** Predict the electrical energy output (PE) of a power plant based on environmental sensor readings.

**Dataset:** `powerplant_data.csv`
- 9,568 samples, 4 features, 1 continuous target
- Features:
  - `AT` — Ambient Temperature
  - `V` — Exhaust Vacuum
  - `AP` — Ambient Pressure
  - `RH` — Relative Humidity
- Target: `PE` — Net hourly electrical energy output (MW)

**Pipeline:**
1. Load and explore data (no missing values)
2. Split into train/test (80/20)
3. Normalize features with `StandardScaler`
4. Convert to PyTorch tensors and create `DataLoader` (batch size = 32)
5. Build and train ANN for 100 epochs with validation tracking
6. Save best model checkpoint (`best_model.pt`)
7. Evaluate with MSE and R² score

**Model Architecture:**
```
Input (4) → Linear → ReLU → Linear(6) → ReLU → Linear(6) → Output(1)
```

**Loss & Optimizer:** `MSELoss` + `Adam`

**Results:**
- Training MSE: ~19.51
- Testing MSE: ~17.82
- R² Score: ~0.938

---

## Requirements

```
pandas
numpy
scikit-learn
torch
matplotlib
```

Install with:
```bash
pip install pandas numpy scikit-learn torch matplotlib
```

---

## Key Concepts Covered

- Building feedforward ANNs with `torch.nn.Sequential`
- Mini-batch training with `DataLoader` and `TensorDataset`
- Feature scaling with `StandardScaler`
- Label encoding for multi-class classification
- Training loop with forward pass, loss computation, backpropagation, and optimizer step
- Model evaluation (accuracy for classification, MSE & R² for regression)
- Saving and loading the best model checkpoint with `torch.save` / `torch.load`
- Loss curve visualization with `matplotlib`
