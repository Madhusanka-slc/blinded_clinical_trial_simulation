# Blinded Clinical Trial Simulation – Cheat-Proof Algorithm

**Applicant:** Chathura Madhusanka
**Email:** [madhusanka.slc@gmail.com](mailto:madhusanka.slc@gmail.com)
**Date:** November 2025

---

## 📋 Project Overview

This project demonstrates a **blinded clinical trial simulation** designed to be fully **cheat-proof**. The goal is to simulate trial outcomes on a real dataset while ensuring that the machine learning model cannot gain any unfair advantage or “peek” at future data.

**Key Objectives:**

1. Find a suitable dataset for clinical trial simulation.
2. Implement a blinded simulation system.
3. Ensure the algorithm is cheat-proof using multiple safeguards.
4. Provide reproducible results with an audit trail.

---

## 📊 Dataset

**Dataset Used:** [Pima Indians Diabetes Dataset](https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv)

**Details:**

* **Patients:** 768
* **Features:** 8 clinical measurements

  * Pregnancies
  * Glucose
  * Blood Pressure
  * Skin Thickness
  * Insulin
  * BMI
  * Diabetes Pedigree Function
  * Age
* **Outcome:** Binary (Diabetes: Yes=1, No=0)
* **Reason for Choice:**

  * Real medical data suitable for predictive modeling.
  * Sufficient sample size to create realistic train/test splits.
  * Publicly available and well-documented.
  * Binary outcome allows clear simulation of treatment vs control arms.

---

## 🛠 What I Did

1. **Loaded and Prepared Data**

   * Added patient IDs and simulated enrollment dates.
   * Created features for stratified randomization.

2. **Created Blinded Treatment Arms**

   * Patients assigned to treatment or control arms using **cryptographic blinding (SHA-256)**.
   * Blinded labels (“A” or “B”) prevent the model from knowing actual treatments during training.

3. **Temporal Holdout Split**

   * Training set: Patients enrolled earlier in the dataset.
   * Test set: Patients enrolled later (“future” patients).
   * Prevents look-ahead bias.

4. **Trained Outcome Prediction Model**

   * Random Forest trained only on historical patients.
   * Scaler, hyperparameters, and preprocessing applied **only to training data**.

5. **Simulated Outcomes on Test Set**

   * Predictions made on held-out patients to represent future trial outcomes.

6. **Unblinded and Analyzed Results**

   * Revealed treatment vs control only after simulation.
   * Recorded metrics like accuracy, AUC, and risk scores by arm.

7. **Audit Trail and Reporting**

   * All operations logged with timestamps.
   * Provides full transparency for verification.

---

## 🔒 Why the Algorithm is Cheat-Proof

1. **Temporal Splitting**

   * Model only trains on past patients; future patients in the test set are completely unseen.
   * Prevents look-ahead bias.

2. **Cryptographic Blinding**

   * SHA-256 hashes mask treatment assignments.
   * Model cannot infer treatment during training, replicating double-blind trials.

3. **Test Set Isolation**

   * Test data never used during preprocessing or model tuning.
   * Predictions are made **once** at final evaluation.

**Outcome:** The model achieves **realistic performance (~74% accuracy, AUC 0.839)** without artificial inflation, proving honest evaluation.

---

## 📁 Files

* `blinded_trial_simulation.py` – Main Python simulation code
* `audit_trail.csv` – Logged operations for transparency
* `README.md` – This explanation

---

## 📌 How to Run

```bash
pip install numpy pandas scikit-learn
python blinded_trial_simulation.py
```

**Expected Output:**

* Blinded treatment assignments
* Predicted outcomes for held-out patients
* Audit trail showing all operations

---

This setup ensures **reproducibility, fairness, and integrity**, demonstrating that the algorithm is truly cheat-proof and suitable for clinical trial simulations.

---
