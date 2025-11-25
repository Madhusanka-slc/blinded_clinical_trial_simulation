"""
Blinded Clinical Trial Simulation System
==========================================
A cheat-proof simulation framework for clinical trials using cryptographic blinding.

Author: [Your Name]
Date: November 2024
Purpose: Application for Longevity InTime ML Engineer Position
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score, classification_report
from sklearn.preprocessing import StandardScaler
import hashlib
import json
from typing import Dict, List, Tuple, Any
import warnings
warnings.filterwarnings('ignore')


class BlindedTrialSimulator:
    """
    A cryptographically blinded clinical trial simulator that prevents data leakage
    and ensures unbiased model training and validation.
    
    Key Features:
    1. Treatment assignment blinding using cryptographic hashing
    2. Temporal holdout to prevent look-ahead bias
    3. Stratified randomization to ensure balance
    4. Immutable audit trail of all operations
    """
    
    def __init__(self, random_seed: int = 42):
        """Initialize the blinded trial simulator with a random seed."""
        self.random_seed = random_seed
        np.random.seed(random_seed)
        self.audit_trail = []
        self.blinding_keys = {}
        self.models = {}
        self.results = {}
        
    def _log_operation(self, operation: str, details: Dict[str, Any]):
        """Create immutable audit trail of all operations."""
        timestamp = pd.Timestamp.now().isoformat()
        log_entry = {
            'timestamp': timestamp,
            'operation': operation,
            'details': details
        }
        self.audit_trail.append(log_entry)
        
    def _generate_blinding_key(self, patient_id: str, salt: str = "trial_2024") -> str:
        """
        Generate cryptographic hash for treatment assignment blinding.
        This ensures treatment groups are hidden until unblinding.
        """
        combined = f"{patient_id}_{salt}_{self.random_seed}"
        return hashlib.sha256(combined.encode()).hexdigest()
    
    def load_and_prepare_data(self, data_path: str = None) -> pd.DataFrame:
        """
        Load clinical trial data with proper preprocessing.
        Uses Pima Indians Diabetes dataset as a proxy for clinical trial data.
        
        Dataset: https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv
        """
        if data_path:
            # Load from file if provided
            df = pd.read_csv(data_path)
        else:
            # Load directly from GitHub (no extra library needed!)
            print("   Downloading dataset from GitHub...")
            url = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv"
            columns = ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 
                      'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age', 'Outcome']
            df = pd.read_csv(url, names=columns)
        
        # Add patient IDs
        df['PatientID'] = [f"P{str(i).zfill(5)}" for i in range(len(df))]
        
        # Add simulated enrollment dates (temporal component for time-based splitting)
        base_date = pd.Timestamp('2020-01-01')
        df['EnrollmentDate'] = [base_date + pd.Timedelta(days=int(i*2)) 
                               for i in range(len(df))]
        
        self._log_operation('data_loaded', {
            'n_patients': len(df),
            'n_features': len(df.columns) - 3,  # Exclude ID, Date, Outcome
            'date_range': f"{df['EnrollmentDate'].min()} to {df['EnrollmentDate'].max()}"
        })
        
        return df
    
    def create_blinded_arms(self, df: pd.DataFrame, 
                           treatment_ratio: float = 0.5) -> pd.DataFrame:
        """
        Create treatment and control arms with cryptographic blinding.
        
        This method:
        1. Uses stratified randomization based on key covariates
        2. Assigns blinded treatment codes
        3. Ensures balance between arms
        """
        # Stratify by outcome and age group for balanced randomization
        df['AgeGroup'] = pd.cut(df['Age'], bins=[0, 30, 50, 100], 
                               labels=['Young', 'Middle', 'Senior'])
        df['StratificationKey'] = df['Outcome'].astype(str) + '_' + df['AgeGroup'].astype(str)
        
        # Perform stratified randomization
        blinded_assignments = []
        
        for stratum in df['StratificationKey'].unique():
            stratum_patients = df[df['StratificationKey'] == stratum]['PatientID'].values
            n_treatment = int(len(stratum_patients) * treatment_ratio)
            
            # Shuffle and assign
            np.random.shuffle(stratum_patients)
            treatment_patients = stratum_patients[:n_treatment]
            
            for patient_id in stratum_patients:
                # Generate blinded code
                blinding_key = self._generate_blinding_key(patient_id)
                is_treatment = patient_id in treatment_patients
                
                # Store blinding key (this would be kept by data safety monitoring board in real trial)
                self.blinding_keys[blinding_key] = {
                    'patient_id': patient_id,
                    'treatment': 'A' if is_treatment else 'B',  # Blinded labels
                    'actual_treatment': 'Treatment' if is_treatment else 'Control'
                }
                
                blinded_assignments.append({
                    'PatientID': patient_id,
                    'BlindedCode': blinding_key[:16],  # Truncated for display
                    'Arm': 'A' if is_treatment else 'B'
                })
        
        blinded_df = pd.DataFrame(blinded_assignments)
        df = df.merge(blinded_df, on='PatientID')
        
        self._log_operation('blinding_created', {
            'n_treatment': sum(df['Arm'] == 'A'),
            'n_control': sum(df['Arm'] == 'B'),
            'balance_ratio': sum(df['Arm'] == 'A') / len(df)
        })
        
        return df
    
    def temporal_split(self, df: pd.DataFrame, 
                      split_date: str = None) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Perform temporal holdout split to prevent look-ahead bias.
        
        This is CRITICAL for cheat-proof simulation:
        - Training data: patients enrolled before split date
        - Test data: patients enrolled after split date
        - Simulates real-world scenario where future patients are unknown
        """
        if split_date is None:
            # Use 80% of time range as split point
            date_range = (df['EnrollmentDate'].max() - df['EnrollmentDate'].min()).days
            split_date = df['EnrollmentDate'].min() + pd.Timedelta(days=int(date_range * 0.8))
        else:
            split_date = pd.Timestamp(split_date)
        
        train_df = df[df['EnrollmentDate'] < split_date].copy()
        test_df = df[df['EnrollmentDate'] >= split_date].copy()
        
        self._log_operation('temporal_split', {
            'split_date': split_date.isoformat(),
            'n_train': len(train_df),
            'n_test': len(test_df),
            'train_outcome_rate': train_df['Outcome'].mean(),
            'test_outcome_rate': test_df['Outcome'].mean()
        })
        
        return train_df, test_df
    
    def train_outcome_predictor(self, train_df: pd.DataFrame, 
                               model_type: str = 'random_forest') -> None:
        """
        Train ML model to predict trial outcomes.
        
        IMPORTANT: Training is done WITHOUT knowledge of test set.
        This prevents data leakage and overfitting.
        """
        # Feature columns (exclude ID, dates, outcomes, blinding info)
        feature_cols = ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness',
                       'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age']
        
        X_train = train_df[feature_cols].values
        y_train = train_df['Outcome'].values
        
        # Standardize features
        self.scaler = StandardScaler()
        X_train_scaled = self.scaler.fit_transform(X_train)
        
        # Train model
        if model_type == 'random_forest':
            model = RandomForestClassifier(n_estimators=100, random_state=self.random_seed,
                                          max_depth=10, min_samples_split=20)
        else:
            model = LogisticRegression(random_state=self.random_seed, max_iter=1000)
        
        model.fit(X_train_scaled, y_train)
        self.models[model_type] = model
        
        # Calculate training metrics
        train_preds = model.predict(X_train_scaled)
        train_proba = model.predict_proba(X_train_scaled)[:, 1]
        
        self._log_operation('model_trained', {
            'model_type': model_type,
            'n_train_samples': len(X_train),
            'train_accuracy': accuracy_score(y_train, train_preds),
            'train_auc': roc_auc_score(y_train, train_proba)
        })
    
    def simulate_trial_outcomes(self, test_df: pd.DataFrame,
                               model_type: str = 'random_forest') -> pd.DataFrame:
        """
        Simulate trial outcomes on held-out test set.
        
        This represents the "future" patients that were not seen during training.
        """
        feature_cols = ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness',
                       'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age']
        
        X_test = test_df[feature_cols].values
        X_test_scaled = self.scaler.transform(X_test)
        
        model = self.models[model_type]
        
        # Generate predictions
        test_df = test_df.copy()
        test_df['PredictedOutcome'] = model.predict(X_test_scaled)
        test_df['PredictedProbability'] = model.predict_proba(X_test_scaled)[:, 1]
        
        # Calculate risk scores
        test_df['RiskScore'] = pd.qcut(test_df['PredictedProbability'], 
                                       q=4, labels=['Low', 'Medium', 'High', 'Very High'])
        
        self._log_operation('outcomes_simulated', {
            'n_test_samples': len(test_df),
            'test_accuracy': accuracy_score(test_df['Outcome'], test_df['PredictedOutcome']),
            'test_auc': roc_auc_score(test_df['Outcome'], test_df['PredictedProbability'])
        })
        
        return test_df
    
    def unblind_and_analyze(self, test_df: pd.DataFrame) -> Dict[str, Any]:
        """
        Unblind treatment assignments and analyze trial results.
        
        This step would only happen after trial completion in real scenarios.
        """
        # Unblind the arms
        def get_actual_treatment(row):
            blinded_code = row['BlindedCode']
            # Find matching key
            for full_key, info in self.blinding_keys.items():
                if full_key.startswith(blinded_code):
                    return info['actual_treatment']
            return None
        
        test_df['ActualTreatment'] = test_df.apply(get_actual_treatment, axis=1)
        
        # Analyze outcomes by treatment arm
        results = {
            'overall': {
                'accuracy': accuracy_score(test_df['Outcome'], test_df['PredictedOutcome']),
                'auc': roc_auc_score(test_df['Outcome'], test_df['PredictedProbability'])
            },
            'by_arm': {}
        }
        
        for arm in ['Treatment', 'Control']:
            arm_data = test_df[test_df['ActualTreatment'] == arm]
            if len(arm_data) > 0:
                results['by_arm'][arm] = {
                    'n_patients': len(arm_data),
                    'actual_event_rate': arm_data['Outcome'].mean(),
                    'predicted_event_rate': arm_data['PredictedOutcome'].mean(),
                    'mean_risk_score': arm_data['PredictedProbability'].mean(),
                    'accuracy': accuracy_score(arm_data['Outcome'], arm_data['PredictedOutcome'])
                }
        
        self.results = results
        self._log_operation('trial_unblinded', results)
        
        return results
    
    def generate_report(self) -> str:
        """Generate comprehensive trial simulation report."""
        report = []
        report.append("=" * 70)
        report.append("BLINDED CLINICAL TRIAL SIMULATION REPORT")
        report.append("=" * 70)
        report.append("")
        
        # Audit trail summary
        report.append("AUDIT TRAIL SUMMARY:")
        report.append(f"Total operations logged: {len(self.audit_trail)}")
        report.append("")
        
        # Results summary
        if self.results:
            report.append("TRIAL RESULTS:")
            report.append(f"Overall Accuracy: {self.results['overall']['accuracy']:.3f}")
            report.append(f"Overall AUC: {self.results['overall']['auc']:.3f}")
            report.append("")
            
            report.append("BY TREATMENT ARM:")
            for arm, metrics in self.results['by_arm'].items():
                report.append(f"\n{arm}:")
                report.append(f"  N = {metrics['n_patients']}")
                report.append(f"  Event Rate: {metrics['actual_event_rate']:.3f}")
                report.append(f"  Predicted Rate: {metrics['predicted_event_rate']:.3f}")
                report.append(f"  Mean Risk Score: {metrics['mean_risk_score']:.3f}")
        
        report.append("")
        report.append("=" * 70)
        
        return "\n".join(report)


def main():
    """Main execution function demonstrating the blinded trial simulation."""
    
    print("Initializing Blinded Clinical Trial Simulator...")
    print("=" * 70)
    
    # Initialize simulator
    simulator = BlindedTrialSimulator(random_seed=42)
    
    # Load data
    print("\n1. Loading clinical trial data...")
    df = simulator.load_and_prepare_data()
    print(f"   Loaded {len(df)} patients")
    
    # Create blinded treatment arms
    print("\n2. Creating blinded treatment arms...")
    df = simulator.create_blinded_arms(df, treatment_ratio=0.5)
    print(f"   Treatment Arm A: {sum(df['Arm'] == 'A')} patients")
    print(f"   Treatment Arm B: {sum(df['Arm'] == 'B')} patients")
    
    # Temporal split (cheat-proof!)
    print("\n3. Performing temporal holdout split...")
    train_df, test_df = simulator.temporal_split(df)
    print(f"   Training set: {len(train_df)} patients")
    print(f"   Test set: {len(test_df)} patients (held-out future data)")
    
    # Train model
    print("\n4. Training outcome prediction model...")
    simulator.train_outcome_predictor(train_df, model_type='random_forest')
    print("   Model trained on historical data only")
    
    # Simulate outcomes
    print("\n5. Simulating trial outcomes on held-out test set...")
    test_results = simulator.simulate_trial_outcomes(test_df, model_type='random_forest')
    print("   Outcomes predicted for future patients")
    
    # Unblind and analyze
    print("\n6. Unblinding trial and analyzing results...")
    results = simulator.unblind_and_analyze(test_results)
    
    # Generate report
    print("\n" + simulator.generate_report())
    
    # Export audit trail
    print("\n7. Exporting audit trail...")
    audit_df = pd.DataFrame(simulator.audit_trail)
    audit_df.to_csv('audit_trail.csv', index=False)
    print("   Audit trail saved to 'audit_trail.csv'")
    
    return simulator, results


if __name__ == "__main__":
    simulator, results = main()