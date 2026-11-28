"""
End-to-End Model Training Pipeline
Trains LSTM, XGBoost, and Random Forest ensemble for stock prediction
"""

import os
import sys
import logging
import argparse
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import Tuple, Dict, List
import warnings

warnings.filterwarnings('ignore')

# Add backend to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'backend'))

from core.data_pipeline import StockDataPipeline, DataPreprocessor, IndianMarketCalendar
from core.feature_engine import FeatureEngineer
from core.news_sentiment import NewsAggregator, SentimentAnalyzer
from core.models import LSTMModel, XGBoostModel, EnsemblePredictor, ModelEvaluator

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('training.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


class StockModelTrainer:
    """Main training orchestrator"""
    
    def __init__(
        self,
        symbols: List[str],
        start_date: str = None,
        end_date: str = None,
        test_size: float = 0.15,
        val_size: float = 0.15,
        models_dir: str = './models',
    ):
        """
        Args:
            symbols: List of stock symbols to train on
            start_date: Training start date (default: 2 years ago)
            end_date: Training end date (default: today)
            test_size: Test set fraction
            val_size: Validation set fraction
            models_dir: Directory to save trained models
        """
        self.symbols = symbols
        self.test_size = test_size
        self.val_size = val_size
        self.models_dir = models_dir
        
        # Set dates
        if end_date is None:
            self.end_date = datetime.now()
        else:
            self.end_date = datetime.strptime(end_date, '%Y-%m-%d')
        
        if start_date is None:
            self.start_date = self.end_date - timedelta(days=730)  # 2 years
        else:
            self.start_date = datetime.strptime(start_date, '%Y-%m-%d')
        
        # Initialize components
        self.pipeline = StockDataPipeline()
        self.feature_engineer = FeatureEngineer()
        self.preprocessor = DataPreprocessor()
        self.ensemble = EnsemblePredictor()
        
        # Create models directory
        os.makedirs(models_dir, exist_ok=True)
        
        logger.info(f"Training configuration:")
        logger.info(f"  Symbols: {', '.join(symbols)}")
        logger.info(f"  Period: {self.start_date.date()} to {self.end_date.date()}")
        logger.info(f"  Models directory: {models_dir}")
    
    def prepare_data(self) -> Tuple[Dict, Dict, Dict]:
        """
        Fetch and prepare training data for all symbols
        
        Returns:
            (train_data, val_data, test_data) - dicts with keys being symbols
        """
        logger.info("\n" + "="*60)
        logger.info("PHASE 1: DATA PREPARATION")
        logger.info("="*60)
        
        all_data = {}
        
        # Fetch data
        logger.info(f"\nFetching historical data for {len(self.symbols)} symbols...")
        
        for symbol in self.symbols:
            try:
                logger.info(f"  Fetching {symbol}...")
                
                period_days = (self.end_date - self.start_date).days
                period_str = f'{period_days}d'
                
                data = self.pipeline.fetch_historical_data(
                    symbol,
                    period=period_str,
                    interval='1d'
                )
                
                if data is None or data.empty:
                    logger.warning(f"✗ No data for {symbol}")
                    continue
                
                # Validate data
                is_valid, issues = self.pipeline.validate_data(data)
                
                if not is_valid:
                    logger.warning(f"✗ Data quality issues: {issues}")
                    continue
                
                all_data[symbol] = data
                logger.info(f"✓ ({len(data)} records)")
            
            except Exception as e:
                logger.error(f"✗ Error fetching {symbol}: {str(e)}")
                continue
        
        logger.info(f"\n✓ Successfully fetched data for {len(all_data)} stocks")
        
        if len(all_data) == 0:
            raise ValueError("No data available for training!")
        
        # Generate features
        logger.info("\nGenerating technical features...")
        
        all_features = {}
        for symbol, data in all_data.items():
            try:
                features = self.feature_engineer.generate_features(data)
                all_features[symbol] = features
                logger.info(f"  ✓ {symbol}: {len(features.columns)} features")
            
            except Exception as e:
                logger.error(f"  ✗ {symbol}: {str(e)}")
                continue
        
        # Create target variable
        logger.info("\nCreating target variables...")
        
        all_targets = {}
        for symbol, features in all_features.items():
            try:
                data = all_data[symbol]
                target = self.feature_engineer.create_target_variable(data, forecast_horizon=5)
                all_targets[symbol] = target
                
                # Show distribution
                bullish = (target == 1).sum()
                neutral = (target == 0.5).sum()
                bearish = (target == 0).sum()
                
                logger.info(f"  ✓ {symbol}: Bullish={bullish}, Neutral={neutral}, Bearish={bearish}")
            
            except Exception as e:
                logger.error(f"  ✗ {symbol}: {str(e)}")
                continue
        
        # Combine all data cleanly
        logger.info("\nCombining data across symbols...")
        
        combined_dfs = []
        for symbol in all_features:
            if symbol in all_targets:
                f_df = all_features[symbol].copy()
                f_df['target_label'] = all_targets[symbol]
                combined_dfs.append(f_df)
                
        if not combined_dfs:
            raise ValueError("No data available for training!")
            
        merged = pd.concat(combined_dfs, axis=0).dropna()
        target_series = merged.pop('target_label')
        combined_features = merged
        combined_targets = target_series
        
        logger.info(f"Total valid samples: {len(combined_features)}")
        
        # Split into train/val/test
        n_samples = len(combined_features)
        test_start = int(n_samples * (1 - self.test_size - self.val_size))
        val_start = int(n_samples * (1 - self.test_size))
        
        train_data = {
            'X': combined_features.iloc[:test_start].values,
            'y': combined_targets.iloc[:test_start].values,
            'columns': list(combined_features.columns),
        }
        
        val_data = {
            'X': combined_features.iloc[test_start:val_start].values,
            'y': combined_targets.iloc[test_start:val_start].values,
            'columns': list(combined_features.columns),
        }
        
        test_data = {
            'X': combined_features.iloc[val_start:].values,
            'y': combined_targets.iloc[val_start:].values,
            'columns': list(combined_features.columns),
        }
        
        logger.info(f"\nData split:")
        logger.info(f"  Train: {len(train_data['X'])} samples")
        logger.info(f"  Val:   {len(val_data['X'])} samples")
        logger.info(f"  Test:  {len(test_data['X'])} samples")
        
        return train_data, val_data, test_data
    
    def train_models(
        self,
        train_data: Dict,
        val_data: Dict,
        test_data: Dict,
    ) -> Dict:
        """Train all models in ensemble"""
        
        logger.info("\n" + "="*60)
        logger.info("PHASE 2: MODEL TRAINING")
        logger.info("="*60)
        
        # Convert target values 0 (bearish), 0.5 (neutral), 1.0 (bullish) to integer classes 0, 1, 2
        def to_class_labels(y_arr):
            arr = np.zeros(len(y_arr), dtype=int)
            arr[y_arr == 0.5] = 1
            arr[y_arr == 1.0] = 2
            return arr

        y_train_cls = to_class_labels(train_data['y'])
        y_val_cls = to_class_labels(val_data['y'])
        y_test_cls = to_class_labels(test_data['y'])

        # Prepare LSTM data (sequences)
        logger.info("\nPreparing LSTM sequences...")
        
        lstm_model = LSTMModel(sequence_length=20, n_features=train_data['X'].shape[1])
        lstm_model.build()
        
        X_train_lstm, y_train_lstm = lstm_model.create_sequences(train_data['X'], y_train_cls)
        X_val_lstm, y_val_lstm = lstm_model.create_sequences(val_data['X'], y_val_cls)
        X_test_lstm, y_test_lstm = lstm_model.create_sequences(test_data['X'], y_test_cls)
        
        logger.info(f"  Train LSTM shape: {X_train_lstm.shape}")
        logger.info(f"  Val LSTM shape:   {X_val_lstm.shape}")
        logger.info(f"  Test LSTM shape:  {X_test_lstm.shape}")
        
        # Train LSTM
        logger.info("\nTraining LSTM model...")
        
        lstm_history = lstm_model.train(
            X_train_lstm, y_train_lstm,
            X_val_lstm, y_val_lstm,
            epochs=15,
            batch_size=32
        )
        
        # Train XGBoost
        logger.info("\nTraining XGBoost model...")
        
        xgb_model = XGBoostModel()
        xgb_model.build(n_features=train_data['X'].shape[1])
        
        feature_names = train_data.get('columns', [f"feature_{i}" for i in range(train_data['X'].shape[1])])
        
        xgb_results = xgb_model.train(
            train_data['X'], y_train_cls,
            val_data['X'], y_val_cls,
            feature_names=feature_names
        )
        
        logger.info(f"  XGBoost accuracy: {xgb_results['validation_accuracy']:.4f}")
        
        # Train Random Forest
        logger.info("\nTraining Random Forest model...")
        
        from sklearn.ensemble import RandomForestClassifier
        
        rf_model = RandomForestClassifier(
            n_estimators=100,
            max_depth=15,
            min_samples_split=5,
            n_jobs=-1,
            random_state=42
        )
        
        rf_model.fit(train_data['X'], y_train_cls)
        
        rf_acc = rf_model.score(val_data['X'], y_val_cls)
        logger.info(f"  Random Forest accuracy: {rf_acc:.4f}")
        
        # Save models
        logger.info("\nSaving models...")
        
        lstm_model.save(os.path.join(self.models_dir, 'lstm_model.keras'))
        xgb_model.save(os.path.join(self.models_dir, 'xgb_model.pkl'))
        
        import joblib
        joblib.dump(rf_model, os.path.join(self.models_dir, 'rf_model.pkl'))
        
        logger.info(f"  ✓ Models saved to {self.models_dir}")
        
        return {
            'lstm_model': lstm_model,
            'xgb_model': xgb_model,
            'rf_model': rf_model,
            'X_test_lstm': X_test_lstm,
            'y_test_lstm': y_test_lstm,
            'X_test_xgb': test_data['X'],
            'y_test': y_test_cls,
        }
    
    def evaluate_models(self, models_dict: Dict) -> Dict:
        """Evaluate trained models on test set"""
        
        logger.info("\n" + "="*60)
        logger.info("PHASE 3: MODEL EVALUATION")
        logger.info("="*60)
        
        evaluator = ModelEvaluator()
        
        # LSTM evaluation
        logger.info("\nLSTM Evaluation:")
        lstm_pred, lstm_probs = models_dict['lstm_model'].predict(models_dict['X_test_lstm'])
        lstm_metrics = evaluator.evaluate(models_dict['y_test_lstm'], lstm_pred, lstm_probs)
        evaluator.print_report(lstm_metrics)
        
        # XGBoost evaluation
        logger.info("\n\nXGBoost Evaluation:")
        xgb_pred, xgb_probs = models_dict['xgb_model'].predict(models_dict['X_test_xgb'])
        xgb_metrics = evaluator.evaluate(models_dict['y_test'], xgb_pred, xgb_probs)
        evaluator.print_report(xgb_metrics)
        
        # Random Forest evaluation
        logger.info("\n\nRandom Forest Evaluation:")
        rf_pred = models_dict['rf_model'].predict(models_dict['X_test_xgb'])
        rf_metrics = evaluator.evaluate(models_dict['y_test'], rf_pred)
        evaluator.print_report(rf_metrics)
        
        return {
            'lstm': lstm_metrics,
            'xgb': xgb_metrics,
            'rf': rf_metrics,
        }


def main():
    """Main training pipeline"""
    
    parser = argparse.ArgumentParser(description='Train stock prediction models')
    parser.add_argument('--symbols', type=str, nargs='+', 
                        default=['RELIANCE.NS', 'TCS.NS', 'HDFCBANK.NS', 'INFY.NS'],
                        help='Stock symbols to train on')
    parser.add_argument('--start-date', type=str, help='Start date (YYYY-MM-DD)')
    parser.add_argument('--end-date', type=str, help='End date (YYYY-MM-DD)')
    parser.add_argument('--models-dir', type=str, default='./models',
                        help='Directory to save models')
    
    args = parser.parse_args()
    
    logger.info("="*60)
    logger.info("STOCK PREDICTION MODEL TRAINING")
    logger.info("="*60)
    
    try:
        # Initialize trainer
        trainer = StockModelTrainer(
            symbols=args.symbols,
            start_date=args.start_date,
            end_date=args.end_date,
            models_dir=args.models_dir,
        )
        
        # Phase 1: Data Preparation
        train_data, val_data, test_data = trainer.prepare_data()
        
        # Phase 2: Model Training
        models_dict = trainer.train_models(train_data, val_data, test_data)
        
        # Phase 3: Evaluation
        metrics = trainer.evaluate_models(models_dict)
        
        logger.info("\n" + "="*60)
        logger.info("✓ TRAINING COMPLETE")
        logger.info("="*60)
        logger.info(f"Models saved to: {trainer.models_dir}")
        logger.info("Next step: Deploy models and start predictions")
        
    except Exception as e:
        logger.error(f"✗ Training failed: {str(e)}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
