"""
Backtesting Engine & Model Explainability
- Simulates trading strategies on historical data
- SHAP-based feature importance and prediction explanations
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Optional
import logging

logger = logging.getLogger(__name__)


class BacktestingEngine:
    """
    Comprehensive backtesting suite for stock prediction strategies
    """
    
    def __init__(self, initial_capital: float = 100000):
        """
        Args:
            initial_capital: Starting capital for the backtest
        """
        self.initial_capital = initial_capital
        self.portfolio_value = initial_capital
        self.trades = []
        self.daily_returns = []
        self.positions = {}
    
    def run_backtest(
        self,
        stock_data: pd.DataFrame,
        predictions: np.ndarray,
        probabilities: np.ndarray,
        entry_confidence: float = 0.65,
        position_size: float = 0.9,  # Risk 90% of capital per trade
    ) -> Dict:
        """
        Run backtest with given predictions and real data
        
        Args:
            stock_data: DataFrame with OHLCV and dates
            predictions: Array of predictions (0=BEARISH, 1=NEUTRAL, 2=BULLISH)
            probabilities: Array of prediction probabilities
            entry_confidence: Minimum confidence to enter trade
            position_size: Fraction of capital to risk per trade
        
        Returns:
            Backtest results with metrics
        """
        initial_price = stock_data['close'].iloc[0]
        cash = self.initial_capital
        position = 0
        entry_price = 0
        
        daily_values = []
        trade_log = []
        
        for i in range(len(stock_data)):
            date = stock_data.index[i]
            current_price = stock_data['close'].iloc[i]
            prediction = predictions[i] if i < len(predictions) else 1
            confidence = np.max(probabilities[i]) if i < len(probabilities) else 0.5
            
            # Entry signal: BULLISH with high confidence
            if position == 0 and prediction == 2 and confidence > entry_confidence:
                position = int((cash * position_size) / current_price)
                cash -= position * current_price
                entry_price = current_price
                
                trade_log.append({
                    'date': date,
                    'type': 'BUY',
                    'price': current_price,
                    'quantity': position,
                    'confidence': confidence,
                })
            
            # Exit signal: BEARISH with high confidence OR stop loss
            elif position > 0 and (
                (prediction == 0 and confidence > entry_confidence) or
                (current_price < entry_price * 0.95)  # -5% stop loss
            ):
                cash += position * current_price
                profit_loss = position * (current_price - entry_price)
                profit_loss_pct = ((current_price - entry_price) / entry_price) * 100
                
                trade_log.append({
                    'date': date,
                    'type': 'SELL',
                    'price': current_price,
                    'quantity': position,
                    'profit_loss': profit_loss,
                    'profit_loss_pct': profit_loss_pct,
                })
                
                position = 0
            
            # Calculate portfolio value
            portfolio_value = cash + (position * current_price)
            daily_values.append({
                'date': date,
                'portfolio_value': portfolio_value,
                'stock_price': current_price,
                'position': position,
            })
        
        # Close remaining position
        if position > 0:
            final_price = stock_data['close'].iloc[-1]
            cash += position * final_price
            profit_loss = position * (final_price - entry_price)
            
            trade_log.append({
                'date': stock_data.index[-1],
                'type': 'SELL (Final)',
                'price': final_price,
                'quantity': position,
                'profit_loss': profit_loss,
            })
        
        # Calculate metrics
        daily_df = pd.DataFrame(daily_values)
        metrics = self._calculate_metrics(daily_df, trade_log)
        
        return {
            'trades': trade_log,
            'daily_values': daily_df,
            'metrics': metrics,
            'final_portfolio_value': cash,
        }
    
    def _calculate_metrics(self, daily_values: pd.DataFrame, trades: List[Dict]) -> Dict:
        """Calculate comprehensive backtesting metrics"""
        
        portfolio_values = daily_values['portfolio_value'].values
        stock_prices = daily_values['stock_price'].values
        
        # Returns
        total_return = ((portfolio_values[-1] - self.initial_capital) / self.initial_capital) * 100
        daily_returns = np.diff(portfolio_values) / portfolio_values[:-1]
        
        # Buy-and-hold benchmark
        buy_hold_return = ((stock_prices[-1] - stock_prices[0]) / stock_prices[0]) * 100
        
        # Sharpe Ratio (annualized)
        risk_free_rate = 0.05  # 5% annual
        daily_rf = risk_free_rate / 252
        
        sharpe_returns = daily_returns - daily_rf
        if np.std(sharpe_returns) > 0:
            sharpe_ratio = np.mean(sharpe_returns) / np.std(sharpe_returns) * np.sqrt(252)
        else:
            sharpe_ratio = 0
        
        # Maximum Drawdown
        cummax = np.maximum.accumulate(portfolio_values)
        drawdown = (portfolio_values - cummax) / cummax
        max_drawdown = np.min(drawdown) * 100
        
        # Win Rate
        winning_trades = len([t for t in trades if t.get('profit_loss_pct', 0) > 0])
        closed_trades = len([t for t in trades if t['type'] in ['SELL', 'SELL (Final)']])
        win_rate = (winning_trades / closed_trades * 100) if closed_trades > 0 else 0
        
        # Average Win/Loss
        wins = [t.get('profit_loss_pct', 0) for t in trades if t.get('profit_loss_pct', 0) > 0]
        losses = [t.get('profit_loss_pct', 0) for t in trades if t.get('profit_loss_pct', 0) < 0]
        
        avg_win = np.mean(wins) if wins else 0
        avg_loss = abs(np.mean(losses)) if losses else 0
        
        # Profit Factor
        total_profit = sum([t.get('profit_loss', 0) for t in trades if t.get('profit_loss', 0) > 0])
        total_loss = abs(sum([t.get('profit_loss', 0) for t in trades if t.get('profit_loss', 0) < 0]))
        
        profit_factor = total_profit / total_loss if total_loss > 0 else float('inf')
        
        return {
            'total_return_pct': total_return,
            'benchmark_return_pct': buy_hold_return,
            'alpha': total_return - buy_hold_return,
            'sharpe_ratio': sharpe_ratio,
            'max_drawdown_pct': max_drawdown,
            'win_rate_pct': win_rate,
            'avg_win_pct': avg_win,
            'avg_loss_pct': avg_loss,
            'profit_factor': profit_factor,
            'total_trades': len([t for t in trades if t['type'] == 'BUY']),
            'winning_trades': winning_trades,
            'losing_trades': closed_trades - winning_trades,
        }


class ModelExplainer:
    """
    SHAP-based explainability for model predictions
    Explains feature contributions to predictions
    """
    
    def __init__(self, model=None, feature_names: List[str] = None):
        """
        Args:
            model: Trained XGBoost or similar model
            feature_names: Names of features used in model
        """
        self.model = model
        self.feature_names = feature_names or []
        self.explainer = None
        self.shap_values = None
    
    def initialize_explainer(self, X_train: np.ndarray):
        """Initialize SHAP explainer"""
        try:
            import shap
            
            # Create SHAP explainer (KernelExplainer for model-agnostic)
            # For XGBoost, TreeExplainer is more efficient
            if hasattr(self.model, 'get_booster'):  # XGBoost
                self.explainer = shap.TreeExplainer(self.model)
            else:
                self.explainer = shap.KernelExplainer(
                    self.model.predict,
                    shap.sample(X_train, 100)  # Sample for efficiency
                )
            
            logger.info("✓ SHAP explainer initialized")
        
        except ImportError:
            logger.warning("SHAP library not available. Explainability disabled.")
    
    def explain_prediction(
        self,
        X: np.ndarray,
        instance_index: int = 0,
    ) -> Dict:
        """
        Explain a single prediction using SHAP
        
        Args:
            X: Feature matrix
            instance_index: Index of instance to explain
        
        Returns:
            Explanation with feature contributions
        """
        if self.explainer is None:
            return self._fallback_explanation(X, instance_index)
        
        try:
            # Calculate SHAP values for the instance
            shap_values = self.explainer.shap_values(X[instance_index:instance_index+1])
            
            # Get feature contributions
            if isinstance(shap_values, list):
                # Multi-class output
                shap_values = shap_values[0]
            
            features_contrib = list(zip(
                self.feature_names,
                shap_values[0],
                X[instance_index]
            ))
            
            # Sort by absolute contribution
            features_contrib.sort(key=lambda x: abs(x[1]), reverse=True)
            
            return {
                'top_features': [
                    {
                        'name': f[0],
                        'contribution': float(f[1]),
                        'value': float(f[2]),
                    }
                    for f in features_contrib[:10]
                ],
                'explanation_type': 'SHAP',
            }
        
        except Exception as e:
            logger.warning(f"SHAP explanation failed: {str(e)}")
            return self._fallback_explanation(X, instance_index)
            
    def explain_with_lime(self, X: np.ndarray, instance_index: int = 0) -> Dict:
        """
        Explain a single prediction using LIME (Local Interpretable Model-agnostic Explanations)
        """
        try:
            from lime.lime_tabular import LimeTabularExplainer
            predict_fn = getattr(self.model, 'predict_proba', None)
            if predict_fn is not None:
                explainer = LimeTabularExplainer(
                    X,
                    feature_names=self.feature_names,
                    class_names=['BEARISH', 'NEUTRAL', 'BULLISH'],
                    mode='classification',
                    random_state=42
                )
                exp = explainer.explain_instance(X[instance_index], predict_fn, num_features=10)
                lime_features = []
                for rule, weight in exp.as_list():
                    lime_features.append({
                        'name': rule,
                        'contribution': float(weight),
                        'value': 0.0
                    })
                return {
                    'top_features': lime_features,
                    'explanation_type': 'LIME',
                }
        except Exception as e:
            logger.warning(f"LIME explanation failed: {e}")
        return self.explain_prediction(X, instance_index)
    
    def _fallback_explanation(self, X: np.ndarray, instance_index: int) -> Dict:
        """
        Fallback explanation using feature value permutation
        """
        if hasattr(self.model, 'feature_importances_'):
            importances = self.model.feature_importances_
            
            features_contrib = list(zip(
                self.feature_names,
                importances,
                X[instance_index]
            ))
            
            features_contrib.sort(key=lambda x: x[1], reverse=True)
            
            return {
                'top_features': [
                    {
                        'name': f[0],
                        'importance': float(f[1]),
                        'value': float(f[2]),
                    }
                    for f in features_contrib[:10]
                ],
                'explanation_type': 'Feature Importance (Fallback)',
            }
        
        return {'explanation': 'Model does not support feature importance'}
    
    @staticmethod
    def generate_text_explanation(prediction: Dict, top_features: List[Dict]) -> str:
        """
        Generate human-readable explanation of prediction
        """
        direction = prediction.get('direction', 'NEUTRAL')
        confidence = prediction.get('confidence', 0.5)
        
        explanation = f"\n📊 **Prediction Explanation**\n"
        explanation += f"Direction: **{direction}** ({confidence*100:.1f}% confidence)\n\n"
        explanation += f"**Key Contributing Factors:**\n"
        
        for i, feature in enumerate(top_features[:5], 1):
            name = feature.get('name', 'Unknown')
            value = feature.get('value', 0)
            contribution = feature.get('contribution', 0)
            
            arrow = "📈" if contribution > 0 else "📉" if contribution < 0 else "➡️"
            
            explanation += f"{i}. {arrow} **{name}**: {value:.2f} (impact: {contribution:.3f})\n"
        
        return explanation


class StrategyTester:
    """
    Test different trading strategies
    """
    
    @staticmethod
    def momentum_strategy(predictions: np.ndarray, probabilities: np.ndarray) -> np.ndarray:
        """
        Momentum-based signals
        BUY: Bullish with high confidence
        SELL: Bearish with high confidence
        """
        signals = np.zeros(len(predictions))
        
        for i in range(len(predictions)):
            max_prob = np.max(probabilities[i])
            
            if predictions[i] == 2 and max_prob > 0.7:  # Bullish
                signals[i] = 1
            elif predictions[i] == 0 and max_prob > 0.7:  # Bearish
                signals[i] = -1
            else:
                signals[i] = 0
        
        return signals
    
    @staticmethod
    def mean_reversion_strategy(prices: np.ndarray, window: int = 20) -> np.ndarray:
        """
        Mean reversion strategy
        BUY when price is below lower band
        SELL when price is above upper band
        """
        sma = pd.Series(prices).rolling(window).mean().values
        std = pd.Series(prices).rolling(window).std().values
        
        signals = np.zeros(len(prices))
        
        for i in range(window, len(prices)):
            lower_band = sma[i] - 2 * std[i]
            upper_band = sma[i] + 2 * std[i]
            
            if prices[i] < lower_band:
                signals[i] = 1  # BUY
            elif prices[i] > upper_band:
                signals[i] = -1  # SELL
            else:
                signals[i] = 0
        
        return signals
    
    @staticmethod
    def ensemble_strategy(signals_list: List[np.ndarray]) -> np.ndarray:
        """
        Combine multiple strategies via voting
        """
        ensemble_signals = np.mean(np.array(signals_list), axis=0)
        
        return np.where(ensemble_signals > 0.2, 1, np.where(ensemble_signals < -0.2, -1, 0))


# ============================================================================
# Reporting
# ============================================================================

def generate_backtest_report(results: Dict) -> str:
    """Generate formatted backtest report"""
    metrics = results['metrics']
    
    report = f"""
╔═══════════════════════════════════════════════════════════════╗
║           BACKTEST REPORT - DETAILED METRICS                 ║
╚═══════════════════════════════════════════════════════════════╝

📊 RETURNS
├─ Total Return:        {metrics['total_return_pct']:>7.2f}%
├─ Buy & Hold:          {metrics['benchmark_return_pct']:>7.2f}%
└─ Alpha (Outperformance): {metrics['alpha']:>7.2f}%

⚡ RISK METRICS
├─ Sharpe Ratio:        {metrics['sharpe_ratio']:>7.2f}
├─ Max Drawdown:        {metrics['max_drawdown_pct']:>7.2f}%
└─ Win Rate:            {metrics['win_rate_pct']:>7.2f}%

💰 TRADE STATISTICS
├─ Total Trades:        {metrics['total_trades']:>7d}
├─ Winning Trades:      {metrics['winning_trades']:>7d}
├─ Losing Trades:       {metrics['losing_trades']:>7d}
├─ Avg Win:             {metrics['avg_win_pct']:>7.2f}%
├─ Avg Loss:            {metrics['avg_loss_pct']:>7.2f}%
└─ Profit Factor:       {metrics['profit_factor']:>7.2f}

"""
    
    return report


# Example usage
if __name__ == "__main__":
    import sys
    sys.path.insert(0, '/home/claude/backend')
    
    from core.data_pipeline import StockDataPipeline
    
    print("=== Backtesting Engine Demo ===\n")
    
    # Fetch real data
    pipeline = StockDataPipeline()
    data = pipeline.fetch_historical_data('RELIANCE.NS', period='1y')
    
    if data is not None:
        # Create dummy predictions
        dummy_predictions = np.random.randint(0, 3, len(data))
        dummy_probs = np.random.dirichlet([1, 1, 1], len(data))
        
        # Run backtest
        engine = BacktestingEngine(initial_capital=100000)
        results = engine.run_backtest(data, dummy_predictions, dummy_probs)
        
        # Print report
        print(generate_backtest_report(results))
        
        print(f"\nTotal Trades Executed: {len(results['trades'])}")
        print(f"Final Portfolio Value: ₹{results['final_portfolio_value']:.2f}")
