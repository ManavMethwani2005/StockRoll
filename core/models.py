"""
Machine Learning Models for Stock Prediction
- LSTM for sequence prediction
- XGBoost for tabular features
- Ensemble voting
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, roc_auc_score
import xgboost as xgb
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
from typing import Tuple, Dict, List, Optional
import logging
import joblib
from datetime import datetime

logger = logging.getLogger(__name__)


class LSTMModel:
    """
    LSTM model for stock price prediction
    Uses sequence of technical indicators to predict next period movement
    """
    
    def __init__(
        self,
        sequence_length: int = 20,
        n_features: int = 30,
        lstm_units: int = 64,
        dropout: float = 0.2,
    ):
        """
        Args:
            sequence_length: Number of time steps in input sequence
            n_features: Number of features per time step
            lstm_units: Number of LSTM units
            dropout: Dropout rate for regularization
        """
        self.sequence_length = sequence_length
        self.n_features = n_features
        self.lstm_units = lstm_units
        self.dropout = dropout
        self.model = None
        self.scaler = StandardScaler()
        
    def build(self):
        """Build LSTM architecture"""
        self.model = models.Sequential([
            layers.Input(shape=(self.sequence_length, self.n_features)),
            layers.LSTM(
                self.lstm_units,
                activation='relu',
                return_sequences=True,
            ),
            layers.Dropout(self.dropout),
            
            layers.LSTM(
                self.lstm_units // 2,
                activation='relu',
                return_sequences=False
            ),
            layers.Dropout(self.dropout),
            
            layers.Dense(32, activation='relu'),
            layers.Dropout(self.dropout),
            
            # Output: 3 classes (bearish, neutral, bullish)
            layers.Dense(3, activation='softmax')
        ])
        
        self.model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        logger.info("Built LSTM model")
    
    def create_sequences(self, X: np.ndarray, y: Optional[np.ndarray] = None) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """
        Create sequences for LSTM training
        
        Args:
            X: 2D array (samples, features)
            y: 1D array of class labels (0, 1, 2)
        
        Returns:
            (seq_X, seq_y) where seq_X has shape (n_sequences, sequence_length, n_features)
        """
        seq_X, seq_y = [], []
        
        for i in range(len(X) - self.sequence_length):
            seq_X.append(X[i:(i + self.sequence_length)])
            if y is not None:
                seq_y.append(int(y[i + self.sequence_length]))
        
        if y is not None:
            return np.array(seq_X), np.array(seq_y, dtype=int)
        return np.array(seq_X), None
    
    def train(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        epochs: int = 50,
        batch_size: int = 32,
    ) -> Dict:
        """
        Train LSTM model
        """
        # Convert labels to one-hot
        y_train_encoded = keras.utils.to_categorical(y_train, num_classes=3)
        y_val_encoded = keras.utils.to_categorical(y_val, num_classes=3)
        
        history = self.model.fit(
            X_train, y_train_encoded,
            validation_data=(X_val, y_val_encoded),
            epochs=epochs,
            batch_size=batch_size,
            verbose=1,
            callbacks=[
                keras.callbacks.EarlyStopping(
                    monitor='val_loss',
                    patience=5,
                    restore_best_weights=True
                ),
                keras.callbacks.ReduceLROnPlateau(
                    monitor='val_loss',
                    factor=0.5,
                    patience=3,
                    min_lr=1e-6
                )
            ]
        )
        
        return history.history
    
    def predict(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Make predictions
        
        Returns:
            (predictions: class indices, probabilities)
        """
        probs = self.model.predict(X)
        predictions = np.argmax(probs, axis=1)
        
        return predictions, probs
    
    def save(self, path: str):
        """Save model"""
        import os
        if not path.endswith('.keras') and not path.endswith('.h5'):
            path = path + '.keras'
        self.model.save(path)
        scaler_path = path + '.scaler.pkl'
        joblib.dump(self.scaler, scaler_path)
        logger.info(f"✓ Saved LSTM model to {path}")
    
    def load(self, path: str):
        """Load model"""
        import os
        actual_path = path
        if not os.path.exists(actual_path):
            if os.path.exists(path.replace('.h5', '.keras')):
                actual_path = path.replace('.h5', '.keras')
            elif os.path.exists(path + '.keras'):
                actual_path = path + '.keras'
            elif os.path.exists(path + '.h5'):
                actual_path = path + '.h5'
        self.model = keras.models.load_model(actual_path)
        scaler_path = actual_path + '.scaler.pkl'
        if os.path.exists(scaler_path):
            self.scaler = joblib.load(scaler_path)
        logger.info(f"✓ Loaded LSTM model from {actual_path}")


class XGBoostModel:
    """
    XGBoost model for stock prediction using tabular features
    Fast training and good explainability
    """
    
    def __init__(
        self,
        max_depth: int = 6,
        learning_rate: float = 0.1,
        n_estimators: int = 100,
        subsample: float = 0.8,
        colsample_bytree: float = 0.8,
    ):
        """
        Args:
            max_depth: Maximum tree depth
            learning_rate: Learning rate (eta)
            n_estimators: Number of boosting rounds
        """
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.n_estimators = n_estimators
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        
        self.model = None
        self.feature_names = None
        self.scaler = StandardScaler()
    
    def build(self, n_features: int):
        """Initialize XGBoost model"""
        self.model = xgb.XGBClassifier(
            max_depth=self.max_depth,
            learning_rate=self.learning_rate,
            n_estimators=self.n_estimators,
            subsample=self.subsample,
            colsample_bytree=self.colsample_bytree,
            num_class=3,
            objective='multi:softprob',
            random_state=42,
            n_jobs=-1,
            tree_method='hist',
            early_stopping_rounds=10,
        )
    
    def train(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        feature_names: Optional[List[str]] = None,
    ) -> Dict:
        """
        Train XGBoost model
        """
        self.feature_names = feature_names
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_val_scaled = self.scaler.transform(X_val)
        
        # Train with early stopping defined in constructor
        self.model.fit(
            X_train_scaled, y_train,
            eval_set=[(X_val_scaled, y_val)],
            verbose=False,
        )
        
        # Evaluate
        val_pred = self.model.predict(X_val_scaled)
        val_acc = accuracy_score(y_val, val_pred)
        
        logger.info(f"✓ XGBoost trained. Val Accuracy: {val_acc:.4f}")
        
        return {
            'validation_accuracy': val_acc,
            'best_iteration': getattr(self.model, 'best_iteration', None),
        }
    
    def predict(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Make predictions
        """
        X_scaled = self.scaler.transform(X)
        probs = self.model.predict_proba(X_scaled)
        predictions = self.model.predict(X_scaled)
        
        return predictions, probs
    
    def get_feature_importance(self, top_n: int = 20) -> pd.DataFrame:
        """
        Get feature importance scores
        """
        importance = self.model.feature_importances_
        
        feature_names = self.feature_names or [f"feature_{i}" for i in range(len(importance))]
        
        df = pd.DataFrame({
            'feature': feature_names,
            'importance': importance,
        }).sort_values('importance', ascending=False)
        
        return df.head(top_n)
    
    def save(self, path: str):
        """Save model"""
        payload = {
            'model': self.model,
            'scaler': self.scaler,
            'feature_names': self.feature_names
        }
        joblib.dump(payload, path)
        logger.info(f"✓ Saved XGBoost model to {path}")
    
    def load(self, path: str):
        """Load model"""
        payload = joblib.load(path)
        if isinstance(payload, dict) and 'model' in payload:
            self.model = payload['model']
            self.scaler = payload.get('scaler', StandardScaler())
            self.feature_names = payload.get('feature_names', None)
        else:
            self.model = payload
        logger.info(f"✓ Loaded XGBoost model from {path}")


class EnsemblePredictor:
    """
    Ensemble of LSTM + XGBoost models for robust predictions
    Uses voting to combine predictions
    """
    
    def __init__(self):
        self.lstm_model = None
        self.xgb_model = None
        self.rf_model = None
        self.weights = {'lstm': 0.4, 'xgb': 0.4, 'rf': 0.2}
        
    def train_ensemble(
        self,
        X_train_lstm: np.ndarray,
        X_train_xgb: np.ndarray,
        y_train: np.ndarray,
        X_val_lstm: np.ndarray,
        X_val_xgb: np.ndarray,
        y_val: np.ndarray,
        feature_names: List[str],
    ):
        """
        Train all models in ensemble
        """
        logger.info("Training LSTM model...")
        self.lstm_model = LSTMModel(sequence_length=20, n_features=X_train_lstm.shape[2])
        self.lstm_model.build()
        self.lstm_model.train(X_train_lstm, y_train, X_val_lstm, y_val, epochs=30)
        
        logger.info("\nTraining XGBoost model...")
        self.xgb_model = XGBoostModel()
        self.xgb_model.build(X_train_xgb.shape[1])
        self.xgb_model.train(X_train_xgb, y_train, X_val_xgb, y_val, feature_names)
        
        logger.info("\nTraining Random Forest model...")
        self.rf_model = RandomForestClassifier(
            n_estimators=100,
            max_depth=15,
            min_samples_split=5,
            n_jobs=-1,
            random_state=42
        )
        self.rf_model.fit(X_train_xgb, y_train)
        rf_acc = accuracy_score(y_val, self.rf_model.predict(X_val_xgb))
        logger.info(f"✓ Random Forest trained. Val Accuracy: {rf_acc:.4f}")
    
    def predict(
        self,
        X_lstm: np.ndarray,
        X_xgb: np.ndarray,
    ) -> Dict:
        """
        Ensemble prediction combining all models
        
        Returns:
            {
                'prediction': 0/1/2 (bearish/neutral/bullish),
                'confidence': 0-1,
                'probabilities': [p_bearish, p_neutral, p_bullish],
                'individual_predictions': {model_name: prediction},
            }
        """
        # Individual predictions
        probs_list = []
        weight_list = []
        individual_preds = {}
        
        if self.lstm_model is not None and getattr(self.lstm_model, 'model', None) is not None and X_lstm is not None:
            try:
                lstm_pred, lstm_probs = self.lstm_model.predict(X_lstm)
                probs_list.append(lstm_probs)
                weight_list.append(self.weights.get('lstm', 0.4))
                individual_preds['lstm'] = lstm_pred
            except Exception as e:
                logger.warning(f"LSTM prediction error: {e}")
                
        if self.xgb_model is not None and getattr(self.xgb_model, 'model', None) is not None:
            try:
                xgb_pred, xgb_probs = self.xgb_model.predict(X_xgb)
                probs_list.append(xgb_probs)
                weight_list.append(self.weights.get('xgb', 0.4))
                individual_preds['xgb'] = xgb_pred
            except Exception as e:
                logger.warning(f"XGBoost prediction error: {e}")
                
        if self.rf_model is not None:
            try:
                rf_pred = self.rf_model.predict(X_xgb)
                rf_probs = self.rf_model.predict_proba(X_xgb)
                probs_list.append(rf_probs)
                weight_list.append(self.weights.get('rf', 0.2))
                individual_preds['random_forest'] = rf_pred
            except Exception as e:
                logger.warning(f"Random Forest prediction error: {e}")
        
        if not probs_list:
            raise ValueError("No models available for prediction in EnsemblePredictor")
            
        # Normalize weights
        total_weight = sum(weight_list)
        norm_weights = [w / total_weight for w in weight_list]
        
        ensemble_probs = np.zeros_like(probs_list[0])
        for p, w in zip(probs_list, norm_weights):
            ensemble_probs += w * p
            
        final_pred = np.argmax(ensemble_probs, axis=1)
        confidence = np.max(ensemble_probs, axis=1)
        
        return {
            'prediction': final_pred,
            'confidence': confidence,
            'probabilities': ensemble_probs,
            'individual_predictions': individual_preds,
        }
    
    def save_models(self, directory: str):
        """Save all models"""
        import os
        os.makedirs(directory, exist_ok=True)
        
        if self.lstm_model is not None and getattr(self.lstm_model, 'model', None) is not None:
            self.lstm_model.save(f"{directory}/lstm_model.keras")
        if self.xgb_model is not None and getattr(self.xgb_model, 'model', None) is not None:
            self.xgb_model.save(f"{directory}/xgb_model.pkl")
        if self.rf_model is not None:
            joblib.dump(self.rf_model, f"{directory}/rf_model.pkl")
        
        logger.info(f"✓ Saved ensemble models to {directory}")
    
    def load_models(self, directory: str):
        """Load all models from directory"""
        import os
        loaded_count = 0
        lstm_path = f"{directory}/lstm_model.keras" if os.path.exists(f"{directory}/lstm_model.keras") else f"{directory}/lstm_model.h5"
        if os.path.exists(lstm_path):
            try:
                self.lstm_model = LSTMModel()
                self.lstm_model.load(lstm_path)
                loaded_count += 1
            except Exception as e:
                logger.warning(f"Could not load LSTM model: {e}")
        
        xgb_path = f"{directory}/xgb_model.pkl"
        if os.path.exists(xgb_path):
            try:
                self.xgb_model = XGBoostModel()
                self.xgb_model.load(xgb_path)
                loaded_count += 1
            except Exception as e:
                logger.warning(f"Could not load XGBoost model: {e}")
                
        rf_path = f"{directory}/rf_model.pkl"
        if os.path.exists(rf_path):
            try:
                self.rf_model = joblib.load(rf_path)
                loaded_count += 1
            except Exception as e:
                logger.warning(f"Could not load Random Forest model: {e}")
                
        logger.info(f"✓ Loaded {loaded_count} models from {directory}")
        return loaded_count > 0

    def explain_prediction(self, X_xgb: np.ndarray, feature_names: List[str] = None) -> Dict:
        """
        Explain prediction using SHAP with tree model (XGBoost or Random Forest)
        """
        try:
            import shap
            model_to_explain = None
            if self.rf_model is not None:
                model_to_explain = self.rf_model
            elif self.xgb_model is not None and getattr(self.xgb_model, 'model', None) is not None:
                model_to_explain = self.xgb_model.model

            if model_to_explain is not None:
                explainer = shap.TreeExplainer(model_to_explain)
                shap_vals = explainer.shap_values(X_xgb)
                
                # Extract SHAP array for instance
                if isinstance(shap_vals, list):
                    shap_arr = shap_vals[0]
                elif len(shap_vals.shape) == 3:
                    shap_arr = shap_vals[:, :, 0]
                else:
                    shap_arr = shap_vals
                
                contributions = []
                f_names = feature_names or (self.xgb_model.feature_names if self.xgb_model else None) or [f"f_{i}" for i in range(X_xgb.shape[1])]
                
                row_shap = shap_arr[0] if len(shap_arr.shape) > 1 else shap_arr
                row_feat = X_xgb[0] if len(X_xgb.shape) > 1 else X_xgb
                
                for name, sv, fv in zip(f_names, row_shap, row_feat):
                    contributions.append({
                        'feature': name,
                        'contribution': float(sv),
                        'value': float(fv)
                    })
                    
                contributions.sort(key=lambda x: abs(x['contribution']), reverse=True)
                return {
                    'status': 'success',
                    'method': 'SHAP (TreeExplainer)',
                    'features': contributions[:10]
                }
        except Exception as e:
            logger.warning(f"SHAP explanation failed: {e}")
            
        # Fallback to feature importance
        if self.rf_model is not None and hasattr(self.rf_model, 'feature_importances_'):
            f_names = feature_names or [f"f_{i}" for i in range(X_xgb.shape[1])]
            imps = self.rf_model.feature_importances_
            row_feat = X_xgb[0] if len(X_xgb.shape) > 1 else X_xgb
            contribs = [
                {'feature': fn, 'contribution': float(imp), 'value': float(fv)}
                for fn, imp, fv in zip(f_names, imps, row_feat)
            ]
            contribs.sort(key=lambda x: x['contribution'], reverse=True)
            return {
                'status': 'fallback',
                'method': 'Feature Importance',
                'features': contribs[:10]
            }
            
        return {'status': 'unavailable', 'features': []}


class ModelEvaluator:
    """
    Comprehensive model evaluation and metrics
    """
    
    @staticmethod
    def evaluate(y_true: np.ndarray, y_pred: np.ndarray, y_probs: np.ndarray = None) -> Dict:
        """
        Calculate comprehensive metrics
        """
        metrics = {
            'accuracy': accuracy_score(y_true, y_pred),
            'f1_weighted': f1_score(y_true, y_pred, average='weighted'),
            'f1_macro': f1_score(y_true, y_pred, average='macro'),
            'confusion_matrix': confusion_matrix(y_true, y_pred).tolist(),
        }
        
        # ROC-AUC for binary classification (if applicable)
        if y_probs is not None and len(np.unique(y_true)) == 2:
            metrics['roc_auc'] = roc_auc_score(y_true, y_probs[:, 1])
        
        return metrics
    
    @staticmethod
    def print_report(metrics: Dict):
        """Print evaluation report"""
        print("\n=== Model Evaluation Report ===")
        print(f"Accuracy: {metrics['accuracy']:.4f}")
        print(f"F1-Score (Weighted): {metrics['f1_weighted']:.4f}")
        print(f"F1-Score (Macro): {metrics['f1_macro']:.4f}")
        
        conf_matrix = np.array(metrics['confusion_matrix'])
        print(f"\nConfusion Matrix:\n{conf_matrix}")
        
        if 'roc_auc' in metrics:
            print(f"ROC-AUC: {metrics['roc_auc']:.4f}")


# Example usage
if __name__ == "__main__":
    print("=== ML Model Training Demo ===\n")
    
    # Dummy data for demo
    n_samples = 200
    n_features = 30
    
    # LSTM expects (samples, sequence_length, features)
    X_train_lstm = np.random.randn(n_samples, 20, n_features)
    y_train = np.random.randint(0, 3, n_samples)
    
    X_val_lstm = np.random.randn(50, 20, n_features)
    y_val = np.random.randint(0, 3, 50)
    
    # XGBoost expects (samples, features)
    X_train_xgb = np.random.randn(n_samples, 30)
    X_val_xgb = np.random.randn(50, 30)
    
    # Test LSTM
    print("Testing LSTM Model...")
    lstm = LSTMModel(sequence_length=20, n_features=n_features)
    lstm.build()
    # lstm.train(X_train_lstm, y_train, X_val_lstm, y_val, epochs=2)
    
    # Test XGBoost
    print("\nTesting XGBoost Model...")
    xgb_model = XGBoostModel()
    xgb_model.build(n_features=30)
    # xgb_model.train(X_train_xgb, y_train, X_val_xgb, y_val)
    
    # Test Ensemble
    print("\nTesting Ensemble...")
    ensemble = EnsemblePredictor()
    # ensemble.train_ensemble(X_train_lstm, X_train_xgb, y_train, X_val_lstm, X_val_xgb, y_val, 
    #                        feature_names=[f"feature_{i}" for i in range(30)])
    
    print("\n✓ All models initialized successfully")
