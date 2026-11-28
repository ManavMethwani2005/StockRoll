import React, { useState, useEffect, useCallback, useRef } from 'react';
import {
  ResponsiveContainer,
  ComposedChart,
  Line,
  Bar,
  Area,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
  ReferenceLine,
  BarChart,
} from 'recharts';
import {
  TrendingUp,
  TrendingDown,
  AlertCircle,
  PieChart,
  Zap,
  Search,
  Loader,
  Lightbulb,
  ArrowUp,
  ArrowDown,
  Activity,
  Clock,
  ShieldAlert,
  BarChart3,
  RefreshCw,
  CheckCircle,
  Info,
  ChevronDown,
  ChevronUp,
  ExternalLink,
  HelpCircle,
  Layers,
  X,
  Sliders,
  DollarSign,
  Maximize2
} from 'lucide-react';

const API_BASE = 'http://localhost:8000';

// Popular Indian NSE stocks with company names and sector classification
const INDIAN_STOCKS_CATALOG = [
  { symbol: 'RELIANCE.NS', name: 'Reliance Industries Ltd', sector: 'Energy' },
  { symbol: 'TCS.NS', name: 'Tata Consultancy Services', sector: 'IT' },
  { symbol: 'HDFCBANK.NS', name: 'HDFC Bank Ltd', sector: 'Banking' },
  { symbol: 'INFY.NS', name: 'Infosys Ltd', sector: 'IT' },
  { symbol: 'ICICIBANK.NS', name: 'ICICI Bank Ltd', sector: 'Banking' },
  { symbol: 'HINDUNILVR.NS', name: 'Hindustan Unilever Ltd', sector: 'FMCG' },
  { symbol: 'ITC.NS', name: 'ITC Ltd', sector: 'FMCG' },
  { symbol: 'LT.NS', name: 'Larsen & Toubro Ltd', sector: 'Infra' },
  { symbol: 'SBIN.NS', name: 'State Bank of India', sector: 'Banking' },
  { symbol: 'BHARTIARTL.NS', name: 'Bharti Airtel Ltd', sector: 'Telecom' },
  { symbol: 'BAJFINANCE.NS', name: 'Bajaj Finance Ltd', sector: 'Finance' },
  { symbol: 'WIPRO.NS', name: 'Wipro Ltd', sector: 'IT' },
  { symbol: 'MARUTI.NS', name: 'Maruti Suzuki India', sector: 'Auto' },
  { symbol: 'SUNPHARMA.NS', name: 'Sun Pharmaceutical', sector: 'Pharma' },
  { symbol: 'ASIANPAINT.NS', name: 'Asian Paints Ltd', sector: 'Consumer' },
  { symbol: 'NESTLEIND.NS', name: 'Nestle India Ltd', sector: 'FMCG' },
  { symbol: 'POWERGRID.NS', name: 'Power Grid Corp of India', sector: 'Utilities' },
  { symbol: 'JSWSTEEL.NS', name: 'JSW Steel Ltd', sector: 'Metals' },
  { symbol: 'TITAN.NS', name: 'Titan Company Ltd', sector: 'Consumer' },
  { symbol: 'TATAMOTORS.NS', name: 'Tata Motors Ltd', sector: 'Auto' },
  { symbol: 'AXISBANK.NS', name: 'Axis Bank Ltd', sector: 'Banking' },
  { symbol: 'KOTAKBANK.NS', name: 'Kotak Mahindra Bank', sector: 'Banking' },
  { symbol: 'HCLTECH.NS', name: 'HCL Technologies Ltd', sector: 'IT' },
  { symbol: 'TECHM.NS', name: 'Tech Mahindra Ltd', sector: 'IT' },
  { symbol: 'ADANIENT.NS', name: 'Adani Enterprises Ltd', sector: 'Conglomerate' },
  { symbol: 'ADANIPORTS.NS', name: 'Adani Ports & SEZ', sector: 'Infra' },
  { symbol: 'TATASTEEL.NS', name: 'Tata Steel Ltd', sector: 'Metals' },
  { symbol: 'NTPC.NS', name: 'NTPC Ltd', sector: 'Utilities' },
  { symbol: 'ONGC.NS', name: 'Oil & Natural Gas Corp', sector: 'Energy' },
  { symbol: 'COALINDIA.NS', name: 'Coal India Ltd', sector: 'Mining' },
  { symbol: 'CIPLA.NS', name: 'Cipla Ltd', sector: 'Pharma' },
  { symbol: 'BAJAJ-AUTO.NS', name: 'Bajaj Auto Ltd', sector: 'Auto' },
  { symbol: 'M&M.NS', name: 'Mahindra & Mahindra Ltd', sector: 'Auto' },
];

export default function StockPredictionDashboard() {
  // Primary State
  const [selectedStock, setSelectedStock] = useState('RELIANCE.NS');
  const [searchInput, setSearchInput] = useState('');
  const [searchSuggestions, setSearchSuggestions] = useState([]);
  const [showSuggestions, setShowSuggestions] = useState(false);
  const [selectedTimeframe, setSelectedTimeframe] = useState('1M'); // 1D, 1W, 1M, 3M, 6M, 1Y
  
  // Data States
  const [stockData, setStockData] = useState(null);
  const [prediction, setPrediction] = useState(null);
  const [explainData, setExplainData] = useState(null);
  const [sentimentData, setSentimentData] = useState(null);
  const [marketIndices, setMarketIndices] = useState([]);
  const [marketStatus, setMarketStatus] = useState('CLOSED');
  const [sectorPerformance, setSectorPerformance] = useState([]);
  const [recommendations, setRecommendations] = useState({ top_buy: [], top_sell: [] });
  const [backtestResults, setBacktestResults] = useState(null);
  const [modelMetrics, setModelMetrics] = useState(null);
  
  // UI & Loading States
  const [loadingStock, setLoadingStock] = useState(true);
  const [loadingPrediction, setLoadingPrediction] = useState(true);
  const [loadingExplain, setLoadingExplain] = useState(false);
  const [loadingBacktest, setLoadingBacktest] = useState(false);
  const [loadingRecommendations, setLoadingRecommendations] = useState(false);
  const [hasFetchedRecommendations, setHasFetchedRecommendations] = useState(false);
  const [loadingNews, setLoadingNews] = useState(true);
  const [error, setError] = useState(null);
  
  // Modals / Tabs
  const [activeTab, setActiveTab] = useState('overview'); // 'overview', 'explainability', 'backtest', 'models'
  const [recommendationsOpen, setRecommendationsOpen] = useState(false);
  const [showOverlays, setShowOverlays] = useState({ sma20: true, sma50: true, volume: true });
  const [currentTime, setCurrentTime] = useState(new Date().toLocaleTimeString('en-IN', { timeZone: 'Asia/Kolkata' }));

  const searchRef = useRef(null);

  // Update live clock every second
  useEffect(() => {
    const timer = setInterval(() => {
      setCurrentTime(new Date().toLocaleTimeString('en-IN', { timeZone: 'Asia/Kolkata' }));
    }, 1000);
    return () => clearInterval(timer);
  }, []);

  // Fetch Market Indices
  const fetchMarketOverview = useCallback(async () => {
    try {
      const res = await fetch(`${API_BASE}/api/market-overview`);
      if (res.ok) {
        const data = await res.json();
        setMarketIndices(data.indices || []);
        setMarketStatus(data.market_status || 'CLOSED');
      }
    } catch (e) {
      console.warn('Could not fetch market overview:', e.message);
    }
  }, []);

  // Fetch Sector Performance
  const fetchSectorPerformance = useCallback(async () => {
    try {
      const res = await fetch(`${API_BASE}/api/sector-performance`);
      if (res.ok) {
        const data = await res.json();
        setSectorPerformance(data.sectors || []);
      }
    } catch (e) {
      console.warn('Could not fetch sector performance:', e.message);
    }
  }, []);

  // Fetch Stock Data
  const fetchStockData = useCallback(async (symbol, timeframe = '1M') => {
    setLoadingStock(true);
    setError(null);
    try {
      const timeframeParamMap = {
        '1D': '1d',
        '1W': '5d',
        '1M': '1mo',
        '3M': '3mo',
        '6M': '6mo',
        '1Y': '1y',
      };
      const period = timeframeParamMap[timeframe] || '1mo';
      const res = await fetch(`${API_BASE}/api/stock-data/${encodeURIComponent(symbol)}?period=${period}`);
      if (!res.ok) {
        throw new Error(res.status === 404 ? `Symbol ${symbol} not found on NSE/BSE` : `Failed to load stock data (${res.status})`);
      }
      const data = await res.json();
      setStockData(data);
    } catch (err) {
      setError(err.message || 'Error fetching stock data');
    } finally {
      setLoadingStock(false);
    }
  }, []);

  // Fetch Stock Prediction
  const fetchStockPrediction = useCallback(async (symbol) => {
    setLoadingPrediction(true);
    setPrediction(null);
    try {
      const res = await fetch(`${API_BASE}/api/predict/${encodeURIComponent(symbol)}`);
      if (res.ok) {
        const data = await res.json();
        setPrediction(data);
      }
    } catch (err) {
      console.warn('Prediction error:', err.message);
    } finally {
      setLoadingPrediction(false);
    }
  }, []);

  // Fetch Explainability (SHAP / LIME)
  const fetchExplainability = useCallback(async (symbol) => {
    setLoadingExplain(true);
    setExplainData(null);
    try {
      const res = await fetch(`${API_BASE}/api/explain/${encodeURIComponent(symbol)}`);
      if (res.ok) {
        const data = await res.json();
        setExplainData(data);
      }
    } catch (err) {
      console.warn('Explainability fetch error:', err.message);
    } finally {
      setLoadingExplain(false);
    }
  }, []);

  // Fetch Sentiment & News
  const fetchSentimentAndNews = useCallback(async (symbol) => {
    setLoadingNews(true);
    setSentimentData(null);
    try {
      const res = await fetch(`${API_BASE}/api/stock-sentiment/${encodeURIComponent(symbol)}`);
      if (res.ok) {
        const data = await res.json();
        setSentimentData(data);
      }
    } catch (err) {
      console.warn('Sentiment fetch error:', err.message);
    } finally {
      setLoadingNews(false);
    }
  }, []);

  // Fetch Backtest
  const runBacktest = useCallback(async (symbol, period = '1y') => {
    setLoadingBacktest(true);
    setBacktestResults(null);
    try {
      const res = await fetch(`${API_BASE}/api/backtest?symbol=${encodeURIComponent(symbol)}&period=${period}`, {
        method: 'POST'
      });
      if (res.ok) {
        const data = await res.json();
        setBacktestResults(data);
      }
    } catch (err) {
      console.warn('Backtest error:', err.message);
    } finally {
      setLoadingBacktest(false);
    }
  }, []);

  // Fetch Recommendations (Top BUY/SELL)
  const fetchRecommendations = useCallback(async () => {
    setLoadingRecommendations(true);
    try {
      const res = await fetch(`${API_BASE}/api/top-recommendations`);
      if (res.ok) {
        const data = await res.json();
        setRecommendations(data);
        setHasFetchedRecommendations(true);
      }
    } catch (err) {
      console.warn('Recommendations fetch error:', err.message);
    } finally {
      setLoadingRecommendations(false);
    }
  }, []);

  // Fetch Model Metrics
  const fetchModelMetrics = useCallback(async () => {
    try {
      const res = await fetch(`${API_BASE}/api/model-metrics`);
      if (res.ok) {
        const data = await res.json();
        setModelMetrics(data);
      }
    } catch (err) {
      console.warn('Model metrics error:', err.message);
    }
  }, []);

  // Initial Load & Global polling
  useEffect(() => {
    fetchMarketOverview();
    fetchSectorPerformance();
    fetchModelMetrics();
    const interval = setInterval(fetchMarketOverview, 60000); // 60s update
    return () => clearInterval(interval);
  }, [fetchMarketOverview, fetchSectorPerformance, fetchModelMetrics]);

  // Load selected stock components
  useEffect(() => {
    fetchStockData(selectedStock, selectedTimeframe);
    fetchStockPrediction(selectedStock);
    fetchSentimentAndNews(selectedStock);
    fetchExplainability(selectedStock);
    runBacktest(selectedStock, '1y');
  }, [selectedStock, selectedTimeframe, fetchStockData, fetchStockPrediction, fetchSentimentAndNews, fetchExplainability, runBacktest]);

  // Autocomplete filtering
  useEffect(() => {
    if (!searchInput.trim()) {
      setSearchSuggestions([]);
      setShowSuggestions(false);
      return;
    }
    const query = searchInput.toLowerCase();
    const matches = INDIAN_STOCKS_CATALOG.filter(
      s => s.symbol.toLowerCase().includes(query) || s.name.toLowerCase().includes(query)
    ).slice(0, 6);
    setSearchSuggestions(matches);
    setShowSuggestions(matches.length > 0);
  }, [searchInput]);

  // Close suggestions when clicking outside
  useEffect(() => {
    function handleClickOutside(event) {
      if (searchRef.current && !searchRef.current.contains(event.target)) {
        setShowSuggestions(false);
      }
    }
    document.addEventListener('mousedown', handleClickOutside);
    return () => document.removeEventListener('mousedown', handleClickOutside);
  }, []);

  // Handle Search Submit
  const handleSearchSubmit = (e) => {
    if (e) e.preventDefault();
    if (searchInput.trim()) {
      let sym = searchInput.trim().toUpperCase();
      if (!sym.includes('.NS') && !sym.includes('.BO')) {
        sym = `${sym}.NS`;
      }
      setSelectedStock(sym);
      setShowSuggestions(false);
      setSearchInput('');
    }
  };

  const selectSuggestion = (stock) => {
    setSelectedStock(stock.symbol);
    setSearchInput('');
    setShowSuggestions(false);
  };

  // Identify company name
  const currentCatalogItem = INDIAN_STOCKS_CATALOG.find(s => s.symbol === selectedStock);
  const companyDisplayName = currentCatalogItem ? currentCatalogItem.name : selectedStock.replace('.NS', '').replace('.BO', '');

  return (
    <div className="min-h-screen bg-[#0a0e1a] text-slate-100 font-sans antialiased selection:bg-blue-600 selection:text-white">
      
      {/* ========================================================================= */}
      {/* 1. TOP HEADER                                                             */}
      {/* ========================================================================= */}
      <header className="sticky top-0 z-50 bg-[#0e1626]/95 backdrop-blur border-b border-slate-800 shadow-xl">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 py-3">
          <div className="flex flex-col md:flex-row items-center justify-between gap-3">
            
            {/* Branding */}
            <div className="flex items-center gap-3 w-full md:w-auto justify-between md:justify-start">
              <div className="flex items-center gap-2.5">
                <div className="w-10 h-10 rounded-xl bg-gradient-to-tr from-blue-600 to-indigo-500 flex items-center justify-center shadow-lg shadow-blue-500/20 border border-blue-400/30">
                  <Zap className="w-5 h-5 text-white" />
                </div>
                <div>
                  <div className="flex items-center gap-2">
                    <h1 className="text-xl font-bold tracking-tight text-white">Stock&Roll</h1>
                    <span className="text-[10px] font-semibold uppercase tracking-wider px-2 py-0.5 rounded-full bg-blue-500/10 text-blue-400 border border-blue-500/20">
                      NSE / BSE AI
                    </span>
                  </div>
                  <p className="text-xs text-slate-400">AI-Powered Indian Stock Analytics & Prediction</p>
                </div>
              </div>

              {/* Mobile Market Status badge */}
              <div className="md:hidden flex items-center gap-2 text-xs">
                <span className={`w-2 h-2 rounded-full ${marketStatus === 'OPEN' ? 'bg-emerald-400 animate-pulse' : 'bg-amber-400'}`} />
                <span className="text-slate-300 font-medium">{marketStatus}</span>
              </div>
            </div>

            {/* Search Box with Autocomplete */}
            <div className="relative w-full md:w-96" ref={searchRef}>
              <form onSubmit={handleSearchSubmit} className="relative flex items-center">
                <Search className="absolute left-3.5 w-4 h-4 text-slate-400 pointer-events-none" />
                <input
                  type="text"
                  placeholder="Search NSE stock (e.g. TCS, RELIANCE, INFY)..."
                  value={searchInput}
                  onChange={(e) => setSearchInput(e.target.value)}
                  onFocus={() => searchInput.trim() && setShowSuggestions(true)}
                  className="w-full bg-[#141d30] text-slate-100 placeholder-slate-500 text-sm pl-10 pr-20 py-2 rounded-lg border border-slate-700/80 focus:border-blue-500 focus:outline-none focus:ring-1 focus:ring-blue-500 transition-all shadow-inner"
                />
                {searchInput && (
                  <button
                    type="button"
                    onClick={() => { setSearchInput(''); setShowSuggestions(false); }}
                    className="absolute right-12 text-slate-400 hover:text-white p-1"
                  >
                    <X className="w-3.5 h-3.5" />
                  </button>
                )}
                <button
                  type="submit"
                  className="absolute right-1.5 px-2.5 py-1 bg-blue-600 hover:bg-blue-500 text-white text-xs font-medium rounded transition shadow"
                >
                  Go
                </button>
              </form>

              {/* Autocomplete Dropdown */}
              {showSuggestions && (
                <div className="absolute left-0 right-0 mt-1.5 bg-[#141e33] border border-slate-700 rounded-lg shadow-2xl overflow-hidden z-50">
                  <div className="px-3 py-1.5 text-[11px] font-semibold text-slate-400 uppercase tracking-wider border-b border-slate-700/50 bg-[#0f1728]">
                    Suggested Stocks
                  </div>
                  {searchSuggestions.map((item) => (
                    <button
                      key={item.symbol}
                      onClick={() => selectSuggestion(item)}
                      className="w-full text-left px-3.5 py-2.5 hover:bg-blue-600/20 transition flex items-center justify-between border-b border-slate-800 last:border-0 group cursor-pointer"
                    >
                      <div>
                        <div className="text-sm font-semibold text-white group-hover:text-blue-400">
                          {item.symbol.replace('.NS', '')}
                        </div>
                        <div className="text-xs text-slate-400 truncate max-w-[220px]">
                          {item.name}
                        </div>
                      </div>
                      <span className="text-[10px] uppercase font-medium px-2 py-0.5 rounded bg-slate-800 text-slate-300">
                        {item.sector}
                      </span>
                    </button>
                  ))}
                </div>
              )}
            </div>

            {/* Desktop Status, Date & Live Clock */}
            <div className="hidden md:flex items-center gap-4 text-xs text-slate-300">
              <div className="flex items-center gap-2 px-3 py-1 rounded-full bg-slate-800/80 border border-slate-700/60 shadow-sm">
                <span className={`w-2 h-2 rounded-full ${marketStatus === 'OPEN' ? 'bg-emerald-400 animate-pulse' : 'bg-amber-400'}`} />
                <span className="font-semibold text-slate-200">
                  NSE/BSE {marketStatus}
                </span>
                <span className="text-slate-500">|</span>
                <span className="text-slate-400 font-mono">{currentTime} IST</span>
              </div>
            </div>

          </div>
        </div>

        {/* ========================================================================= */}
        {/* 2. MARKET OVERVIEW TICKER BAR (NIFTY 50, SENSEX, BANK NIFTY)             */}
        {/* ========================================================================= */}
        <div className="border-t border-slate-800/80 bg-[#0b101d] px-4 sm:px-6 py-2 overflow-x-auto scrollbar-none">
          <div className="max-w-7xl mx-auto flex items-center justify-between gap-6 min-w-[680px]">
            <div className="flex items-center gap-2 text-xs font-semibold text-slate-400 uppercase tracking-wider flex-shrink-0">
              <Activity className="w-3.5 h-3.5 text-blue-400" />
              <span>Key Benchmarks:</span>
            </div>
            
            <div className="flex items-center gap-4 sm:gap-8 flex-1 justify-around">
              {marketIndices.length > 0 ? (
                marketIndices.map((idx) => (
                  <div key={idx.symbol} className="flex items-center gap-2 text-xs">
                    <span className="font-bold text-slate-300">{idx.name}:</span>
                    <span className="font-mono font-semibold text-white">
                      ₹{idx.price.toLocaleString('en-IN', { minimumFractionDigits: 2 })}
                    </span>
                    <span
                      className={`inline-flex items-center gap-0.5 font-mono font-medium px-1.5 py-0.5 rounded text-[11px] ${
                        idx.change >= 0
                          ? 'bg-emerald-500/10 text-emerald-400 border border-emerald-500/20'
                          : 'bg-rose-500/10 text-rose-400 border border-rose-500/20'
                      }`}
                    >
                      {idx.change >= 0 ? '+' : ''}{idx.change_percent.toFixed(2)}%
                    </span>
                  </div>
                ))
              ) : (
                <div className="text-xs text-slate-400 flex items-center gap-2">
                  <Loader className="w-3 h-3 animate-spin text-blue-400" />
                  <span>Loading live NSE/BSE indices...</span>
                </div>
              )}
            </div>

            <div className="text-[11px] text-slate-400 flex-shrink-0 font-medium">
              Data: NSE/BSE Official Feeds (Last Close / Live)
            </div>
          </div>
        </div>
      </header>

      {/* ========================================================================= */}
      {/* 3. MAIN DASHBOARD CONTENT                                                 */}
      {/* ========================================================================= */}
      <main className="max-w-7xl mx-auto px-4 sm:px-6 py-6 space-y-6">

        {/* Global Error Banner if any */}
        {error && (
          <div className="p-4 rounded-xl bg-rose-950/40 border border-rose-500/50 flex items-center justify-between text-rose-200 text-sm shadow-lg">
            <div className="flex items-center gap-3">
              <AlertCircle className="w-5 h-5 text-rose-400 flex-shrink-0" />
              <span>{error}</span>
            </div>
            <button
              onClick={() => fetchStockData(selectedStock, selectedTimeframe)}
              className="px-3 py-1 bg-rose-600 hover:bg-rose-500 text-white rounded text-xs font-semibold transition"
            >
              Retry
            </button>
          </div>
        )}

        {/* Quick Stock Selector Bar */}
        <div className="bg-[#101828] border border-slate-800 rounded-xl p-3.5 shadow-md">
          <div className="flex items-center justify-between mb-2 px-1">
            <span className="text-xs font-bold uppercase tracking-wider text-slate-400 flex items-center gap-2">
              <Zap className="w-3.5 h-3.5 text-blue-400" /> Quick Stock Selection (NSE Bluechips)
            </span>
            <span className="text-[11px] text-slate-400 hidden sm:inline">Click any ticker to analyze</span>
          </div>
          <div className="flex items-center gap-1.5 overflow-x-auto pb-1 scrollbar-thin">
            {INDIAN_STOCKS_CATALOG.slice(0, 18).map((st) => {
              const isSelected = selectedStock === st.symbol;
              const shortSym = st.symbol.replace('.NS', '');
              return (
                <button
                  key={st.symbol}
                  onClick={() => setSelectedStock(st.symbol)}
                  className={`px-3 py-1.5 rounded-lg text-xs font-medium whitespace-nowrap transition-all flex items-center gap-1.5 border cursor-pointer ${
                    isSelected
                      ? 'bg-blue-600 text-white border-blue-400 shadow-md shadow-blue-500/20'
                      : 'bg-[#152033] hover:bg-slate-700/70 text-slate-300 border-slate-700/60'
                  }`}
                >
                  <span className="font-bold">{shortSym}</span>
                </button>
              );
            })}
          </div>
        </div>

        {/* AI Recommendations Accordion (Top 5 BUY / SELL) */}
        <div className="bg-[#101828] border border-slate-800 rounded-xl overflow-hidden shadow-lg transition-all">
          <button
            onClick={() => {
              setRecommendationsOpen(!recommendationsOpen);
              if (!recommendationsOpen && !hasFetchedRecommendations) {
                fetchRecommendations();
              }
            }}
            className="w-full px-5 py-4 flex items-center justify-between hover:bg-slate-800/40 transition cursor-pointer"
          >
            <div className="flex items-center gap-3">
              <div className="w-8 h-8 rounded-lg bg-emerald-500/10 border border-emerald-500/20 flex items-center justify-center text-emerald-400">
                <TrendingUp className="w-4 h-4" />
              </div>
              <div className="text-left">
                <h2 className="text-sm sm:text-base font-bold text-white flex items-center gap-2">
                  AI Recommendations: Top 5 BUY & SELL Opportunities
                  <span className="text-[10px] font-semibold uppercase px-2 py-0.5 rounded-full bg-emerald-500/10 text-emerald-400 border border-emerald-500/20">
                    Watchlist Scan
                  </span>
                </h2>
                <p className="text-xs text-slate-400">Ensemble model rankings across top Indian bluechips</p>
              </div>
            </div>

            <div className="flex items-center gap-3">
              {loadingRecommendations && (
                <Loader className="w-4 h-4 text-blue-400 animate-spin" />
              )}
              <div className={`text-slate-400 p-1 rounded hover:bg-slate-700 transition ${recommendationsOpen ? 'rotate-180' : ''}`}>
                <ChevronDown className="w-4 h-4" />
              </div>
            </div>
          </button>

          {recommendationsOpen && (
            <div className="p-5 border-t border-slate-800/80 bg-[#0d1322]">
              {loadingRecommendations ? (
                <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                  {[1, 2].map((n) => (
                    <div key={n} className="p-4 rounded-xl bg-slate-800/30 border border-slate-700/50 space-y-3 animate-pulse">
                      <div className="h-4 bg-slate-700 rounded w-1/3" />
                      <div className="h-10 bg-slate-700/60 rounded" />
                      <div className="h-10 bg-slate-700/60 rounded" />
                    </div>
                  ))}
                </div>
              ) : (
                <div className="grid grid-cols-1 md:grid-cols-2 gap-5">
                  {/* BUY SIGNALS */}
                  <div className="bg-[#121c2d] p-4 rounded-xl border border-emerald-500/30 shadow-inner">
                    <div className="flex items-center justify-between mb-3 border-b border-slate-700/60 pb-2">
                      <span className="text-xs font-bold uppercase tracking-wider text-emerald-400 flex items-center gap-1.5">
                        <ArrowUp className="w-4 h-4" /> High-Conviction BUY Signals
                      </span>
                      <span className="text-[11px] text-slate-400">Sort: Confidence</span>
                    </div>
                    <div className="space-y-2">
                      {recommendations.top_buy.length > 0 ? (
                        recommendations.top_buy.map((item, idx) => (
                          <button
                            key={item.symbol}
                            onClick={() => setSelectedStock(item.symbol)}
                            className="w-full p-2.5 rounded-lg bg-[#162338] hover:bg-emerald-950/30 border border-slate-700/60 hover:border-emerald-500/40 transition flex items-center justify-between text-left group cursor-pointer"
                          >
                            <div className="flex items-center gap-2.5">
                              <span className="text-xs font-mono font-bold text-slate-400">#{idx + 1}</span>
                              <div>
                                <span className="text-sm font-bold text-white group-hover:text-emerald-400 transition">
                                  {item.name}
                                </span>
                                <p className="text-[11px] text-slate-400">{item.reason}</p>
                              </div>
                            </div>
                            <div className="text-right">
                              <div className="text-sm font-mono font-bold text-white">₹{item.price}</div>
                              <span className="inline-block text-[10px] font-semibold text-emerald-400 bg-emerald-500/10 px-1.5 py-0.5 rounded border border-emerald-500/20">
                                {item.confidence}% Conf (+{item.expected_movement}%)
                              </span>
                            </div>
                          </button>
                        ))
                      ) : (
                        <div className="text-xs text-slate-400 text-center py-4">No active strong BUY signals currently found.</div>
                      )}
                    </div>
                  </div>

                  {/* SELL / AVOID SIGNALS */}
                  <div className="bg-[#121c2d] p-4 rounded-xl border border-rose-500/30 shadow-inner">
                    <div className="flex items-center justify-between mb-3 border-b border-slate-700/60 pb-2">
                      <span className="text-xs font-bold uppercase tracking-wider text-rose-400 flex items-center gap-1.5">
                        <ArrowDown className="w-4 h-4" /> High-Risk SELL / AVOID Signals
                      </span>
                      <span className="text-[11px] text-slate-400">Sort: Confidence</span>
                    </div>
                    <div className="space-y-2">
                      {recommendations.top_sell.length > 0 ? (
                        recommendations.top_sell.map((item, idx) => (
                          <button
                            key={item.symbol}
                            onClick={() => setSelectedStock(item.symbol)}
                            className="w-full p-2.5 rounded-lg bg-[#162338] hover:bg-rose-950/30 border border-slate-700/60 hover:border-rose-500/40 transition flex items-center justify-between text-left group cursor-pointer"
                          >
                            <div className="flex items-center gap-2.5">
                              <span className="text-xs font-mono font-bold text-slate-400">#{idx + 1}</span>
                              <div>
                                <span className="text-sm font-bold text-white group-hover:text-rose-400 transition">
                                  {item.name}
                                </span>
                                <p className="text-[11px] text-slate-400">{item.reason}</p>
                              </div>
                            </div>
                            <div className="text-right">
                              <div className="text-sm font-mono font-bold text-white">₹{item.price}</div>
                              <span className="inline-block text-[10px] font-semibold text-rose-400 bg-rose-500/10 px-1.5 py-0.5 rounded border border-rose-500/20">
                                {item.confidence}% Conf ({item.expected_movement}%)
                              </span>
                            </div>
                          </button>
                        ))
                      ) : (
                        <div className="text-xs text-slate-400 text-center py-4">No active strong SELL signals currently found.</div>
                      )}
                    </div>
                  </div>
                </div>
              )}

              <div className="mt-4 flex items-center justify-between">
                <span className="text-xs text-slate-400">
                  Last updated: {recommendations.timestamp ? new Date(recommendations.timestamp).toLocaleTimeString() : 'Recently'}
                </span>
                <button
                  onClick={fetchRecommendations}
                  disabled={loadingRecommendations}
                  className="px-3.5 py-1.5 bg-blue-600 hover:bg-blue-500 disabled:opacity-50 text-white text-xs font-semibold rounded-lg flex items-center gap-1.5 transition shadow"
                >
                  <RefreshCw className={`w-3.5 h-3.5 ${loadingRecommendations ? 'animate-spin' : ''}`} />
                  Refresh Recommendation Scan
                </button>
              </div>
            </div>
          )}
        </div>

        {/* ========================================================================= */}
        {/* 4. STOCK OVERVIEW HEADER HERO CARD                                       */}
        {/* ========================================================================= */}
        <div className="bg-[#101828] border border-slate-800 rounded-2xl p-5 sm:p-6 shadow-xl relative overflow-hidden">
          <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-6">
            
            {/* Left Stock Details */}
            <div className="space-y-2">
              <div className="flex items-center gap-3">
                <span className="text-xs font-semibold uppercase px-2.5 py-0.5 rounded bg-blue-500/10 text-blue-400 border border-blue-500/20">
                  NSE Listed
                </span>
                <span className="text-xs text-slate-400">Exchange: National Stock Exchange (India)</span>
              </div>
              
              <div className="flex items-baseline gap-3">
                <h1 className="text-3xl sm:text-4xl font-black tracking-tight text-white font-mono">
                  {selectedStock.replace('.NS', '')}
                </h1>
                <span className="text-lg sm:text-xl text-slate-300 font-medium">
                  {companyDisplayName}
                </span>
              </div>

              {/* Price & Change */}
              <div className="flex flex-wrap items-baseline gap-4 pt-1">
                <span className="text-4xl sm:text-5xl font-extrabold text-white font-mono tracking-tight">
                  ₹{stockData ? stockData.current_price.toLocaleString('en-IN', { minimumFractionDigits: 2 }) : '---'}
                </span>

                {stockData && (
                  <div className="flex items-center gap-2">
                    <span
                      className={`inline-flex items-center gap-1 font-mono font-bold text-base sm:text-lg px-2.5 py-1 rounded-lg ${
                        stockData.price_change >= 0
                          ? 'bg-emerald-500/10 text-emerald-400 border border-emerald-500/30'
                          : 'bg-rose-500/10 text-rose-400 border border-rose-500/30'
                      }`}
                    >
                      {stockData.price_change >= 0 ? <TrendingUp className="w-4 h-4" /> : <TrendingDown className="w-4 h-4" />}
                      {stockData.price_change >= 0 ? '+' : ''}₹{stockData.price_change.toFixed(2)} ({stockData.day_change.toFixed(2)}%)
                    </span>
                    <span className="text-xs text-slate-400">Day Change</span>
                  </div>
                )}
              </div>
            </div>

            {/* Right: AI Prediction Badge & Summary */}
            <div className="flex flex-col sm:flex-row items-stretch sm:items-center gap-3">
              {prediction ? (
                <div
                  className={`p-4 sm:p-5 rounded-2xl border text-center flex-1 sm:min-w-[220px] shadow-xl ${
                    prediction.direction === 'BULLISH'
                      ? 'bg-gradient-to-b from-emerald-950/40 to-slate-900 border-emerald-500/40 shadow-emerald-950/30'
                      : prediction.direction === 'BEARISH'
                      ? 'bg-gradient-to-b from-rose-950/40 to-slate-900 border-rose-500/40 shadow-rose-950/30'
                      : 'bg-gradient-to-b from-amber-950/40 to-slate-900 border-amber-500/40 shadow-amber-950/30'
                  }`}
                >
                  <span className="text-[11px] font-bold uppercase tracking-wider text-slate-400 block mb-1">
                    AI Forecast ({prediction.prediction_horizon})
                  </span>
                  
                  <div className="flex items-center justify-center gap-2 my-1">
                    {prediction.direction === 'BULLISH' ? (
                      <ArrowUp className="w-6 h-6 text-emerald-400" />
                    ) : prediction.direction === 'BEARISH' ? (
                      <ArrowDown className="w-6 h-6 text-rose-400" />
                    ) : (
                      <Activity className="w-6 h-6 text-amber-400" />
                    )}
                    <span
                      className={`text-2xl font-black tracking-wider ${
                        prediction.direction === 'BULLISH'
                          ? 'text-emerald-400'
                          : prediction.direction === 'BEARISH'
                          ? 'text-rose-400'
                          : 'text-amber-400'
                      }`}
                    >
                      {prediction.signal} ({prediction.direction})
                    </span>
                  </div>

                  <div className="text-xs text-slate-300 font-mono mt-1">
                    Confidence: <span className="font-bold text-white">{(prediction.confidence * 100).toFixed(1)}%</span>
                    <span className="text-slate-500 mx-1.5">•</span>
                    Exp: <span className={`font-bold ${prediction.expected_movement >= 0 ? 'text-emerald-400' : 'text-rose-400'}`}>
                      {prediction.expected_movement >= 0 ? '+' : ''}{prediction.expected_movement}%
                    </span>
                  </div>
                </div>
              ) : (
                <div className="p-4 rounded-xl bg-slate-800/40 border border-slate-700/60 animate-pulse text-center min-w-[200px]">
                  <div className="h-4 bg-slate-700 rounded w-24 mx-auto mb-2" />
                  <div className="h-7 bg-slate-700 rounded w-32 mx-auto" />
                </div>
              )}
            </div>

          </div>

          {/* Key Stock Statistics Grid */}
          <div className="grid grid-cols-2 sm:grid-cols-4 lg:grid-cols-6 gap-3 mt-6 pt-5 border-t border-slate-800">
            <StatPill label="Day High" value={stockData ? `₹${stockData.high.toFixed(2)}` : '---'} />
            <StatPill label="Day Low" value={stockData ? `₹${stockData.low.toFixed(2)}` : '---'} />
            <StatPill label="Open" value={stockData ? `₹${stockData.open.toFixed(2)}` : '---'} />
            <StatPill label="Volume" value={stockData ? (stockData.volume > 10000000 ? `${(stockData.volume / 10000000).toFixed(2)} Cr` : `${(stockData.volume / 100000).toFixed(2)} L`) : '---'} />
            <StatPill label="52W High" value={stockData?.week_high_52 ? `₹${stockData.week_high_52.toFixed(2)}` : '---'} />
            <StatPill label="52W Low" value={stockData?.week_low_52 ? `₹${stockData.week_low_52.toFixed(2)}` : '---'} />
          </div>
        </div>

        {/* ========================================================================= */}
        {/* 5. INTERACTIVE STOCK CHART (1D, 1W, 1M, 3M, 6M, 1Y)                     */}
        {/* ========================================================================= */}
        <div className="bg-[#101828] border border-slate-800 rounded-2xl p-5 sm:p-6 shadow-xl space-y-4">
          
          {/* Chart Controls Header */}
          <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4 border-b border-slate-800/80 pb-4">
            <div className="flex items-center gap-3">
              <div className="w-8 h-8 rounded-lg bg-blue-500/10 border border-blue-500/20 flex items-center justify-center text-blue-400">
                <BarChart3 className="w-4 h-4" />
              </div>
              <div>
                <h2 className="text-base font-bold text-white flex items-center gap-2">
                  Technical Price & Volume Chart
                  <span className="text-[10px] font-mono px-2 py-0.5 rounded bg-slate-800 text-slate-300">
                    NSE Live Historical
                  </span>
                </h2>
                <p className="text-xs text-slate-400">Real OHLC, Volume bars, and Moving Average overlays</p>
              </div>
            </div>

            {/* Timeframe Buttons & Overlay Toggles */}
            <div className="flex flex-wrap items-center gap-2">
              {/* Overlays toggle */}
              <div className="flex items-center gap-1.5 mr-2 text-xs">
                <button
                  onClick={() => setShowOverlays(prev => ({ ...prev, sma20: !prev.sma20 }))}
                  className={`px-2 py-1 rounded text-[11px] font-mono transition border ${
                    showOverlays.sma20
                      ? 'bg-amber-500/20 text-amber-300 border-amber-500/40'
                      : 'bg-slate-800 text-slate-400 border-slate-700'
                  }`}
                >
                  SMA 20
                </button>
                <button
                  onClick={() => setShowOverlays(prev => ({ ...prev, sma50: !prev.sma50 }))}
                  className={`px-2 py-1 rounded text-[11px] font-mono transition border ${
                    showOverlays.sma50
                      ? 'bg-blue-500/20 text-blue-300 border-blue-500/40'
                      : 'bg-slate-800 text-slate-400 border-slate-700'
                  }`}
                >
                  SMA 50
                </button>
              </div>

              {/* Timeframe buttons */}
              <div className="inline-flex rounded-lg bg-[#141e30] p-1 border border-slate-700/80">
                {['1W', '1M', '3M', '6M', '1Y'].map((tf) => (
                  <button
                    key={tf}
                    onClick={() => setSelectedTimeframe(tf)}
                    className={`px-2.5 py-1 text-xs font-semibold rounded-md transition ${
                      selectedTimeframe === tf
                        ? 'bg-blue-600 text-white shadow'
                        : 'text-slate-400 hover:text-white'
                    }`}
                  >
                    {tf}
                  </button>
                ))}
              </div>
            </div>
          </div>

          {/* Recharts Composed Price + Volume Chart */}
          <div className="w-full h-[400px] pt-2">
            {loadingStock ? (
              <div className="w-full h-full flex flex-col items-center justify-center gap-3 text-slate-400">
                <Loader className="w-8 h-8 text-blue-400 animate-spin" />
                <span className="text-sm">Fetching real historical data from NSE...</span>
              </div>
            ) : stockData?.history && stockData.history.length > 0 ? (
              <ResponsiveContainer width="100%" height="100%">
                <ComposedChart data={stockData.history} margin={{ top: 10, right: 10, left: 0, bottom: 0 }}>
                  <defs>
                    <linearGradient id="priceGradient" x1="0" y1="0" x2="0" y2="1">
                      <stop offset="5%" stopColor="#3b82f6" stopOpacity={0.35} />
                      <stop offset="95%" stopColor="#3b82f6" stopOpacity={0.0} />
                    </linearGradient>
                  </defs>
                  
                  <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" vertical={false} />
                  
                  <XAxis
                    dataKey="date"
                    stroke="#64748b"
                    tick={{ fontSize: 11 }}
                    tickLine={false}
                    axisLine={{ stroke: '#334155' }}
                  />
                  
                  {/* Left Axis: Price */}
                  <YAxis
                    yAxisId="priceAxis"
                    domain={['auto', 'auto']}
                    stroke="#64748b"
                    orientation="right"
                    tick={{ fontSize: 11 }}
                    tickLine={false}
                    axisLine={{ stroke: '#334155' }}
                    tickFormatter={(val) => `₹${val}`}
                  />
                  
                  {/* Right Axis: Volume */}
                  <YAxis
                    yAxisId="volumeAxis"
                    domain={[0, 'dataMax * 3.5']}
                    orientation="left"
                    hide={true}
                  />

                  <Tooltip content={<CustomChartTooltip />} />
                  <Legend verticalAlign="top" height={36} wrapperStyle={{ fontSize: '12px' }} />

                  {/* Volume Bars */}
                  {showOverlays.volume && (
                    <Bar
                      yAxisId="volumeAxis"
                      dataKey="volume"
                      name="Volume"
                      fill="#334155"
                      opacity={0.4}
                      barSize={8}
                    />
                  )}

                  {/* Price Area / Line */}
                  <Area
                    yAxisId="priceAxis"
                    type="monotone"
                    dataKey="close"
                    name="Close Price"
                    stroke="#3b82f6"
                    strokeWidth={2.5}
                    fillOpacity={1}
                    fill="url(#priceGradient)"
                  />

                  {/* SMA 20 Overlay */}
                  {showOverlays.sma20 && (
                    <Line
                      yAxisId="priceAxis"
                      type="monotone"
                      dataKey="sma_20"
                      name="20-Day SMA"
                      stroke="#f59e0b"
                      strokeWidth={1.5}
                      dot={false}
                    />
                  )}

                  {/* SMA 50 Overlay */}
                  {showOverlays.sma50 && (
                    <Line
                      yAxisId="priceAxis"
                      type="monotone"
                      dataKey="sma_50"
                      name="50-Day SMA"
                      stroke="#06b6d4"
                      strokeWidth={1.5}
                      dot={false}
                    />
                  )}
                </ComposedChart>
              </ResponsiveContainer>
            ) : (
              <div className="w-full h-full flex items-center justify-center text-slate-400 text-sm">
                No historical price records available for this period.
              </div>
            )}
          </div>

          <div className="flex items-center justify-between text-xs text-slate-400 border-t border-slate-800/60 pt-3">
            <span className="flex items-center gap-1.5">
              <span className="w-2.5 h-2.5 rounded-full bg-blue-500 inline-block" /> Price
              <span className="w-2.5 h-2.5 rounded-full bg-amber-500 inline-block ml-2" /> SMA 20
              <span className="w-2.5 h-2.5 rounded-full bg-cyan-500 inline-block ml-2" /> SMA 50
            </span>
            <span>Values in INR (₹) • Data updated with NSE closing session</span>
          </div>
        </div>

        {/* ========================================================================= */}
        {/* 6. TECHNICAL INDICATORS & AI PREDICTION DETAILS (TWO COLUMNS)             */}
        {/* ========================================================================= */}
        <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
          
          {/* Left Column: AI Prediction Breakdown & Why This Prediction */}
          <div className="lg:col-span-2 space-y-6">
            
            {/* Prediction Breakdown Card */}
            <div className="bg-[#101828] border border-slate-800 rounded-2xl p-5 sm:p-6 shadow-xl space-y-5">
              <div className="flex items-center justify-between border-b border-slate-800/80 pb-3">
                <div className="flex items-center gap-2.5">
                  <Lightbulb className="w-5 h-5 text-amber-400" />
                  <h3 className="text-base font-bold text-white">AI Prediction & Multi-Factor Drivers</h3>
                </div>
                <span className="text-xs font-mono text-slate-400">
                  Model: Voting Ensemble
                </span>
              </div>

              {loadingPrediction ? (
                <div className="py-12 flex flex-col items-center justify-center gap-2 text-slate-400">
                  <Loader className="w-6 h-6 animate-spin text-amber-400" />
                  <span className="text-xs">Computing ensemble predictions (LSTM + XGBoost + RF)...</span>
                </div>
              ) : (
                <>
                  {/* Factors Contribution Bars */}
                  <div className="space-y-4 bg-[#0d1322] p-4 rounded-xl border border-slate-800/80">
                    <span className="text-xs font-bold uppercase tracking-wider text-slate-400 block mb-2">
                      Factor Contributions to Directional Prediction
                    </span>
                    
                    <FactorProgressBar
                      title="Technical Trend Momentum"
                      score={prediction?.trend_contribution || 0.5}
                      label={prediction?.trend_contribution > 0.6 ? 'Bullish Alignment' : prediction?.trend_contribution < 0.4 ? 'Bearish Headwind' : 'Neutral Range'}
                      color="blue"
                    />
                    <FactorProgressBar
                      title="Real News & Market Sentiment"
                      score={prediction?.sentiment_contribution || 0.5}
                      label={prediction?.sentiment_contribution > 0.6 ? 'Positive Sentiment' : prediction?.sentiment_contribution < 0.4 ? 'Negative Sentiment' : 'Balanced Sentiment'}
                      color="emerald"
                    />
                    <FactorProgressBar
                      title="Institutional Volume Dynamics"
                      score={prediction?.volume_contribution || 0.5}
                      label={prediction?.volume_contribution > 0.65 ? 'Elevated Volume / Spike' : 'Average Volume'}
                      color="purple"
                    />
                  </div>

                  {/* "Why this prediction?" Structured Reasoning */}
                  {prediction?.explanation && (
                    <div className="bg-gradient-to-r from-blue-950/20 to-slate-900 rounded-xl p-4 border border-blue-500/30 space-y-2.5">
                      <h4 className="text-sm font-bold text-white flex items-center gap-2">
                        <CheckCircle className="w-4 h-4 text-emerald-400" />
                        {prediction.explanation.headline}
                      </h4>
                      
                      <div className="space-y-1.5 pl-1">
                        {prediction.explanation.reasons.map((reason, i) => (
                          <div key={i} className="text-xs text-slate-300 flex items-start gap-2">
                            <span className="text-blue-400 mt-0.5">•</span>
                            <span>{reason}</span>
                          </div>
                        ))}
                      </div>

                      <p className="text-[11px] text-slate-400 italic pt-1 border-t border-slate-800">
                        {prediction.explanation.summary}
                      </p>
                    </div>
                  )}
                </>
              )}
            </div>

            {/* EXPLAINABLE AI SECTION (SHAP / LIME FEATURE ATTRIBUTIONS) */}
            <div className="bg-[#101828] border border-slate-800 rounded-2xl p-5 sm:p-6 shadow-xl space-y-4">
              <div className="flex items-center justify-between border-b border-slate-800/80 pb-3">
                <div className="flex items-center gap-2.5">
                  <Layers className="w-5 h-5 text-indigo-400" />
                  <div>
                    <h3 className="text-base font-bold text-white">
                      Why did the model predict this? (SHAP Feature Contributions)
                    </h3>
                    <p className="text-xs text-slate-400">
                      Real Shapley attribution values explaining feature impacts on the model's decision
                    </p>
                  </div>
                </div>
                <span className="text-xs font-mono px-2 py-0.5 rounded bg-indigo-500/10 text-indigo-300 border border-indigo-500/20">
                  {explainData?.method || 'SHAP TreeExplainer'}
                </span>
              </div>

              {loadingExplain ? (
                <div className="py-8 flex flex-col items-center justify-center gap-2 text-slate-400">
                  <Loader className="w-6 h-6 animate-spin text-indigo-400" />
                  <span className="text-xs">Computing SHAP feature contributions...</span>
                </div>
              ) : explainData?.features && explainData.features.length > 0 ? (
                <div className="space-y-3">
                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                    {explainData.features.slice(0, 8).map((f) => {
                      const isPositive = f.contribution >= 0;
                      return (
                        <div
                          key={f.feature}
                          className="p-3 rounded-lg bg-[#0e1628] border border-slate-800 flex items-center justify-between"
                        >
                          <div>
                            <span className="text-xs font-semibold text-slate-200 block">
                              {f.display_name}
                            </span>
                            <span className="text-[11px] font-mono text-slate-400">
                              Value: {f.value}
                            </span>
                          </div>
                          
                          <div className="text-right">
                            <span
                              className={`inline-block font-mono text-xs font-bold px-2 py-0.5 rounded ${
                                isPositive
                                  ? 'bg-emerald-500/10 text-emerald-400 border border-emerald-500/20'
                                  : 'bg-rose-500/10 text-rose-400 border border-rose-500/20'
                              }`}
                            >
                              {isPositive ? '+' : ''}{f.contribution.toFixed(4)}
                            </span>
                            <span className="text-[10px] text-slate-400 block mt-0.5">
                              {isPositive ? 'Bullish Weight' : 'Bearish Weight'}
                            </span>
                          </div>
                        </div>
                      );
                    })}
                  </div>

                  <p className="text-[11px] text-slate-400 bg-slate-900/60 p-2.5 rounded-lg border border-slate-800">
                    💡 <strong>Interpretability Insight:</strong> Positive SHAP values pushed the model's confidence toward BULLISH, while negative values exerted BEARISH downward force. No simulated or fabricated values are displayed.
                  </p>
                </div>
              ) : (
                <div className="text-xs text-slate-400 text-center py-6">
                  Explainability values will generate automatically once technical features are evaluated.
                </div>
              )}
            </div>

          </div>

          {/* Right Column: Technical Indicators & Sector Momentum */}
          <div className="space-y-6">

            {/* Technical Indicators Box */}
            <div className="bg-[#101828] border border-slate-800 rounded-2xl p-5 shadow-xl space-y-4">
              <div className="flex items-center justify-between border-b border-slate-800/80 pb-2.5">
                <span className="text-xs font-bold uppercase tracking-wider text-slate-400 flex items-center gap-1.5">
                  <Sliders className="w-3.5 h-3.5 text-blue-400" /> Technical Indicators
                </span>
                <span className="text-[11px] text-slate-400 font-mono">14-Day Lookback</span>
              </div>

              {stockData?.indicators ? (
                <div className="space-y-4">
                  {/* RSI */}
                  <IndicatorMetricCard
                    name="Relative Strength Index (RSI)"
                    value={stockData.indicators.rsi_14 ? stockData.indicators.rsi_14.toFixed(1) : '---'}
                    status={
                      stockData.indicators.rsi_14 >= 70
                        ? 'Overbought (>70)'
                        : stockData.indicators.rsi_14 <= 30
                        ? 'Oversold (<30)'
                        : 'Neutral (30-70)'
                    }
                    badgeColor={
                      stockData.indicators.rsi_14 >= 70
                        ? 'rose'
                        : stockData.indicators.rsi_14 <= 30
                        ? 'emerald'
                        : 'blue'
                    }
                    description="Measures magnitude of recent price changes to evaluate overbought or oversold conditions."
                  />

                  {/* MACD */}
                  <IndicatorMetricCard
                    name="MACD Histogram & Signal"
                    value={stockData.indicators.macd ? stockData.indicators.macd.toFixed(2) : '---'}
                    status={
                      stockData.indicators.macd_histogram > 0 ? 'Bullish Crossover (+)' : 'Bearish Crossover (-)'
                    }
                    badgeColor={stockData.indicators.macd_histogram > 0 ? 'emerald' : 'rose'}
                    description="Trend-following momentum indicator showing the relationship between two exponential moving averages."
                  />

                  {/* Bollinger Bands */}
                  <IndicatorMetricCard
                    name="Bollinger Band Width %"
                    value={stockData.indicators.bb_width ? `${stockData.indicators.bb_width.toFixed(2)}%` : '---'}
                    status={
                      stockData.indicators.bb_width < 5.0 ? 'Volatility Squeeze' : 'Normal Volatility'
                    }
                    badgeColor={stockData.indicators.bb_width < 5.0 ? 'amber' : 'blue'}
                    description="Measures price volatility relative to 20-day moving average. Squeeze often precedes big breakouts."
                  />

                  {/* ADX Trend Strength */}
                  <IndicatorMetricCard
                    name="Average Directional Index (ADX)"
                    value={stockData.indicators.adx_14 ? stockData.indicators.adx_14.toFixed(1) : '---'}
                    status={stockData.indicators.adx_14 > 25 ? 'Strong Trend (>25)' : 'Weak / Rangebound (<25)'}
                    badgeColor={stockData.indicators.adx_14 > 25 ? 'emerald' : 'slate'}
                    description="Quantifies trend strength regardless of trend direction."
                  />

                  {/* Volume Spike Ratio */}
                  <IndicatorMetricCard
                    name="Volume / 20-Day SMA Ratio"
                    value={stockData.indicators.volume_ratio ? `${stockData.indicators.volume_ratio.toFixed(2)}x` : '---'}
                    status={stockData.indicators.volume_ratio > 1.25 ? 'High Volume Surge' : 'Standard Volume'}
                    badgeColor={stockData.indicators.volume_ratio > 1.25 ? 'emerald' : 'slate'}
                    description="Compares current bar volume to the 20-day average trading volume."
                  />
                </div>
              ) : (
                <div className="py-6 text-center text-xs text-slate-400">Loading indicator computations...</div>
              )}
            </div>

            {/* Sector Performance Card */}
            <div className="bg-[#101828] border border-slate-800 rounded-2xl p-5 shadow-xl space-y-4">
              <div className="flex items-center justify-between border-b border-slate-800/80 pb-2.5">
                <span className="text-xs font-bold uppercase tracking-wider text-slate-400 flex items-center gap-1.5">
                  <PieChart className="w-3.5 h-3.5 text-blue-400" /> Sector Momentum (NSE)
                </span>
                <span className="text-[11px] text-slate-400">5-Day Return</span>
              </div>

              <div className="space-y-2.5">
                {sectorPerformance.map((sec) => (
                  <div key={sec.name} className="flex items-center justify-between text-xs p-2 rounded-lg bg-[#0e1628] border border-slate-800">
                    <span className="font-semibold text-slate-200">{sec.name}</span>
                    <div className="flex items-center gap-2">
                      <span className={`font-mono font-bold ${sec.momentum >= 0 ? 'text-emerald-400' : 'text-rose-400'}`}>
                        {sec.momentum >= 0 ? '+' : ''}{sec.momentum.toFixed(2)}%
                      </span>
                      <span
                        className={`text-[10px] font-bold px-1.5 py-0.5 rounded ${
                          sec.signal === 'BUY'
                            ? 'bg-emerald-500/10 text-emerald-400 border border-emerald-500/20'
                            : sec.signal === 'SELL'
                            ? 'bg-rose-500/10 text-rose-400 border border-rose-500/20'
                            : 'bg-amber-500/10 text-amber-400 border border-amber-500/20'
                        }`}
                      >
                        {sec.signal}
                      </span>
                    </div>
                  </div>
                ))}
              </div>
            </div>

          </div>
        </div>

        {/* ========================================================================= */}
        {/* 7. STRATEGY BACKTESTING SECTION (REAL HISTORICAL METRICS)                */}
        {/* ========================================================================= */}
        <div className="bg-[#101828] border border-slate-800 rounded-2xl p-5 sm:p-6 shadow-xl space-y-4">
          <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 border-b border-slate-800/80 pb-3">
            <div className="flex items-center gap-3">
              <div className="w-8 h-8 rounded-lg bg-emerald-500/10 border border-emerald-500/20 flex items-center justify-center text-emerald-400">
                <Activity className="w-4 h-4" />
              </div>
              <div>
                <h3 className="text-base font-bold text-white flex items-center gap-2">
                  Strategy Backtesting Suite ({selectedStock.replace('.NS', '')})
                </h3>
                <p className="text-xs text-slate-400">Simulates trading signals on actual 1-year historical price series</p>
              </div>
            </div>

            <button
              onClick={() => runBacktest(selectedStock, '1y')}
              disabled={loadingBacktest}
              className="px-3.5 py-1.5 bg-blue-600 hover:bg-blue-500 disabled:opacity-50 text-white text-xs font-semibold rounded-lg flex items-center gap-1.5 transition self-start sm:self-auto"
            >
              <RefreshCw className={`w-3.5 h-3.5 ${loadingBacktest ? 'animate-spin' : ''}`} />
              Re-run Backtest
            </button>
          </div>

          {loadingBacktest ? (
            <div className="py-8 flex flex-col items-center justify-center gap-2 text-slate-400">
              <Loader className="w-6 h-6 animate-spin text-emerald-400" />
              <span className="text-xs">Simulating historical trading strategy...</span>
            </div>
          ) : backtestResults?.metrics ? (
            <div className="space-y-4">
              {/* Backtest Metrics Cards */}
              <div className="grid grid-cols-2 sm:grid-cols-4 lg:grid-cols-6 gap-3">
                <BacktestMetricCard
                  label="Strategy Return"
                  value={`${backtestResults.metrics.total_return_pct >= 0 ? '+' : ''}${backtestResults.metrics.total_return_pct}%`}
                  isPositive={backtestResults.metrics.total_return_pct >= 0}
                />
                <BacktestMetricCard
                  label="Buy & Hold Return"
                  value={`${backtestResults.metrics.benchmark_return_pct >= 0 ? '+' : ''}${backtestResults.metrics.benchmark_return_pct}%`}
                  isPositive={backtestResults.metrics.benchmark_return_pct >= 0}
                />
                <BacktestMetricCard
                  label="Alpha (Outperformance)"
                  value={`${backtestResults.metrics.alpha >= 0 ? '+' : ''}${backtestResults.metrics.alpha}%`}
                  isPositive={backtestResults.metrics.alpha >= 0}
                />
                <BacktestMetricCard
                  label="Win Rate"
                  value={`${backtestResults.metrics.win_rate_pct}%`}
                  isPositive={backtestResults.metrics.win_rate_pct >= 50}
                />
                <BacktestMetricCard
                  label="Max Drawdown"
                  value={`${backtestResults.metrics.max_drawdown_pct}%`}
                  isPositive={backtestResults.metrics.max_drawdown_pct > -15}
                />
                <BacktestMetricCard
                  label="Sharpe Ratio"
                  value={`${backtestResults.metrics.sharpe_ratio}`}
                  isPositive={backtestResults.metrics.sharpe_ratio > 1.0}
                />
              </div>

              {/* Trade Log Preview */}
              {backtestResults.recent_trades && backtestResults.recent_trades.length > 0 && (
                <div className="bg-[#0c1220] p-4 rounded-xl border border-slate-800">
                  <div className="text-xs font-semibold text-slate-400 mb-2 uppercase tracking-wider">
                    Recent Executed Simulated Trades:
                  </div>
                  <div className="overflow-x-auto">
                    <table className="w-full text-xs text-left text-slate-300">
                      <thead>
                        <tr className="border-b border-slate-800 text-slate-400 font-medium">
                          <th className="py-1.5">Date</th>
                          <th className="py-1.5">Action</th>
                          <th className="py-1.5">Exec Price</th>
                          <th className="py-1.5">Shares</th>
                          <th className="py-1.5">P&L %</th>
                        </tr>
                      </thead>
                      <tbody>
                        {backtestResults.recent_trades.map((t, idx) => (
                          <tr key={idx} className="border-b border-slate-800/40 last:border-0 font-mono">
                            <td className="py-1.5">{t.date}</td>
                            <td className="py-1.5 font-bold">
                              <span className={t.type.includes('BUY') ? 'text-emerald-400' : 'text-rose-400'}>
                                {t.type}
                              </span>
                            </td>
                            <td className="py-1.5">₹{t.price}</td>
                            <td className="py-1.5">{t.quantity}</td>
                            <td className={`py-1.5 font-bold ${t.profit_loss_pct >= 0 ? 'text-emerald-400' : 'text-rose-400'}`}>
                              {t.profit_loss_pct !== undefined ? `${t.profit_loss_pct >= 0 ? '+' : ''}${t.profit_loss_pct}%` : '---'}
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              )}
            </div>
          ) : (
            <div className="text-xs text-slate-400 text-center py-4">Click Re-run to compute backtest metrics.</div>
          )}
        </div>

        {/* ========================================================================= */}
        {/* 8. LATEST NEWS & LIVE SENTIMENT ANALYSIS                                 */}
        {/* ========================================================================= */}
        <div className="bg-[#101828] border border-slate-800 rounded-2xl p-5 sm:p-6 shadow-xl space-y-4">
          <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 border-b border-slate-800/80 pb-3">
            <div className="flex items-center gap-3">
              <div className="w-8 h-8 rounded-lg bg-blue-500/10 border border-blue-500/20 flex items-center justify-center text-blue-400">
                <AlertCircle className="w-4 h-4" />
              </div>
              <div>
                <h3 className="text-base font-bold text-white flex items-center gap-2">
                  Live Financial News & Sentiment Analysis ({companyDisplayName})
                </h3>
                <p className="text-xs text-slate-400">Real-time headlines analyzed with Indian market NLP dictionary</p>
              </div>
            </div>

            {/* Sentiment breakdown summary */}
            {sentimentData && (
              <div className="flex items-center gap-3 text-xs">
                <span className="text-slate-400">Sentiment:</span>
                <span
                  className={`font-bold px-2 py-0.5 rounded text-xs ${
                    sentimentData.sentiment_label === 'POSITIVE'
                      ? 'bg-emerald-500/10 text-emerald-400 border border-emerald-500/20'
                      : sentimentData.sentiment_label === 'NEGATIVE'
                      ? 'bg-rose-500/10 text-rose-400 border border-rose-500/20'
                      : 'bg-amber-500/10 text-amber-400 border border-amber-500/20'
                  }`}
                >
                  {sentimentData.sentiment_label} ({sentimentData.sentiment_score * 100}%)
                </span>
                <span className="text-slate-500">|</span>
                <span className="text-emerald-400">+{sentimentData.positive_count || 0}</span>
                <span className="text-slate-400">{sentimentData.neutral_count || 0}</span>
                <span className="text-rose-400">-{sentimentData.negative_count || 0}</span>
              </div>
            )}
          </div>

          {/* Articles list */}
          <div className="grid grid-cols-1 md:grid-cols-2 gap-3.5 pt-1">
            {loadingNews ? (
              <div className="col-span-2 py-8 flex flex-col items-center justify-center gap-2 text-slate-400">
                <Loader className="w-6 h-6 animate-spin text-blue-400" />
                <span className="text-xs">Fetching real-time financial headlines & sentiment for {companyDisplayName}...</span>
              </div>
            ) : sentimentData?.latest_news && sentimentData.latest_news.length > 0 ? (
              sentimentData.latest_news.map((item, idx) => (
                <div
                  key={idx}
                  className="p-3.5 rounded-xl bg-[#0d1424] border border-slate-800 hover:border-slate-700 transition flex flex-col justify-between gap-2.5"
                >
                  <div>
                    <div className="flex items-center justify-between gap-2 mb-1.5">
                      <span className="text-[11px] font-semibold text-blue-400 uppercase tracking-wider">
                        {item.source}
                      </span>
                      <span
                        className={`text-[10px] font-bold px-1.5 py-0.5 rounded ${
                          item.sentiment === 'POSITIVE'
                            ? 'bg-emerald-500/10 text-emerald-400 border border-emerald-500/20'
                            : item.sentiment === 'NEGATIVE'
                            ? 'bg-rose-500/10 text-rose-400 border border-rose-500/20'
                            : 'bg-amber-500/10 text-amber-400 border border-amber-500/20'
                        }`}
                      >
                        {item.sentiment}
                      </span>
                    </div>
                    <p className="text-sm font-medium text-slate-200 line-clamp-2">
                      {item.title}
                    </p>
                  </div>

                  <div className="flex items-center justify-between text-[11px] text-slate-400 pt-2 border-t border-slate-800/60">
                    <span>{item.published || 'Today'}</span>
                    {item.url && (
                      <a
                        href={item.url}
                        target="_blank"
                        rel="noreferrer"
                        className="text-blue-400 hover:text-blue-300 flex items-center gap-1 font-medium"
                      >
                        Read Full Story <ExternalLink className="w-3 h-3" />
                      </a>
                    )}
                  </div>
                </div>
              ))
            ) : (
              <div className="col-span-2 text-center text-xs text-slate-400 py-6">
                No recent specific headlines found for this stock. Market sentiment defaulted to neutral.
              </div>
            )}
          </div>
        </div>

        {/* ========================================================================= */}
        {/* 9. ML ARCHITECTURE & MODEL METRICS SECTION                               */}
        {/* ========================================================================= */}
        {modelMetrics && (
          <div className="bg-[#101828] border border-slate-800 rounded-2xl p-5 sm:p-6 shadow-xl space-y-4">
            <div className="flex items-center justify-between border-b border-slate-800/80 pb-3">
              <div className="flex items-center gap-2.5">
                <Layers className="w-5 h-5 text-blue-400" />
                <h3 className="text-base font-bold text-white">
                  Active Machine Learning Architecture
                </h3>
              </div>
              <span className="text-xs font-mono text-emerald-400 px-2 py-0.5 rounded bg-emerald-500/10 border border-emerald-500/20">
                Models Trained & Active
              </span>
            </div>

            <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
              <ModelInfoCard
                name="LSTM Network"
                weight="40% Voting Weight"
                accuracy={modelMetrics.models?.lstm?.accuracy}
                purpose={modelMetrics.models?.lstm?.purpose}
                details="Sequence window: 20 days × 41 features. Learns non-linear cyclic temporal behavior."
              />
              <ModelInfoCard
                name="XGBoost Classifier"
                weight="40% Voting Weight"
                accuracy={modelMetrics.models?.xgboost?.accuracy}
                purpose={modelMetrics.models?.xgboost?.purpose}
                details="Gradient-boosted decision trees over 41 tabular technical indicators with early stopping."
              />
              <ModelInfoCard
                name="Random Forest"
                weight="20% Voting Weight"
                accuracy={modelMetrics.models?.random_forest?.accuracy}
                purpose={modelMetrics.models?.random_forest?.purpose}
                details="Ensemble bagging with 100 estimators. Supplies tree structure for SHAP explainability."
              />
            </div>
          </div>
        )}

      </main>

      {/* ========================================================================= */}
      {/* 10. POLISHED FOOTER                                                       */}
      {/* ========================================================================= */}
      <footer className="border-t border-slate-800 bg-[#070b14] py-8 px-4 sm:px-6 mt-12 text-slate-400">
        <div className="max-w-7xl mx-auto flex flex-col md:flex-row items-center justify-between gap-4">
          <div className="space-y-1 text-center md:text-left">
            <div className="flex items-center justify-center md:justify-start gap-2">
              <Zap className="w-4 h-4 text-blue-400" />
              <span className="text-sm font-bold text-white">Stock&Roll</span>
              <span className="text-xs text-slate-500">| AI Stock Predictions for NSE/BSE</span>
            </div>
            <p className="text-xs text-slate-400">
              Powered by FastAPI, PyTorch/TensorFlow, XGBoost, Scikit-Learn, SHAP, and React.
            </p>
          </div>

          <div className="max-w-md text-[11px] text-slate-400 text-center md:text-right">
            <ShieldAlert className="w-3.5 h-3.5 inline mr-1 text-amber-400" />
            <strong>Educational & Academic Disclaimer:</strong> This platform is designed for research, portfolio demonstration, and educational purposes. Not financial or SEBI-registered investment advice.
          </div>
        </div>
      </footer>

    </div>
  );
}

// ============================================================================
// SUB-COMPONENTS
// ============================================================================

function StatPill({ label, value }) {
  return (
    <div className="bg-[#0e1628] rounded-xl p-2.5 border border-slate-800/80">
      <span className="text-[11px] text-slate-400 block font-medium">{label}</span>
      <span className="text-sm font-mono font-bold text-slate-100 mt-0.5 block truncate">{value}</span>
    </div>
  );
}

function FactorProgressBar({ title, score, label, color = 'blue' }) {
  const percentage = Math.round(score * 100);
  const colorMap = {
    blue: 'bg-blue-500',
    emerald: 'bg-emerald-500',
    purple: 'bg-purple-500',
  };

  return (
    <div>
      <div className="flex justify-between items-center text-xs mb-1">
        <span className="font-semibold text-slate-200">{title}</span>
        <span className="font-mono text-slate-300">
          {percentage}% ({label})
        </span>
      </div>
      <div className="w-full bg-slate-800 rounded-full h-2 overflow-hidden border border-slate-700/50">
        <div
          className={`h-full rounded-full ${colorMap[color] || 'bg-blue-500'} transition-all duration-500`}
          style={{ width: `${percentage}%` }}
        />
      </div>
    </div>
  );
}

function IndicatorMetricCard({ name, value, status, badgeColor = 'blue', description }) {
  const badgeClasses = {
    emerald: 'bg-emerald-500/10 text-emerald-400 border-emerald-500/20',
    rose: 'bg-rose-500/10 text-rose-400 border-rose-500/20',
    amber: 'bg-amber-500/10 text-amber-400 border-amber-500/20',
    blue: 'bg-blue-500/10 text-blue-400 border-blue-500/20',
    slate: 'bg-slate-800 text-slate-300 border-slate-700',
  };

  return (
    <div className="p-3 rounded-xl bg-[#0e1628] border border-slate-800 space-y-1.5">
      <div className="flex items-center justify-between">
        <span className="text-xs font-semibold text-slate-200">{name}</span>
        <span className="text-xs font-mono font-bold text-white">{value}</span>
      </div>
      <div className="flex items-center justify-between">
        <span className={`text-[10px] font-bold px-2 py-0.5 rounded border ${badgeClasses[badgeColor] || badgeClasses.blue}`}>
          {status}
        </span>
      </div>
      <p className="text-[10px] text-slate-400 leading-tight pt-1 border-t border-slate-800/60">{description}</p>
    </div>
  );
}

function BacktestMetricCard({ label, value, isPositive }) {
  return (
    <div className="p-3 rounded-xl bg-[#0e1628] border border-slate-800 text-center">
      <span className="text-[11px] text-slate-400 block font-medium">{label}</span>
      <span className={`text-base font-mono font-extrabold mt-0.5 block ${isPositive ? 'text-emerald-400' : 'text-rose-400'}`}>
        {value}
      </span>
    </div>
  );
}

function ModelInfoCard({ name, weight, accuracy, purpose, details }) {
  return (
    <div className="p-4 rounded-xl bg-[#0d1322] border border-slate-800 space-y-2">
      <div className="flex items-center justify-between">
        <span className="text-sm font-bold text-white">{name}</span>
        <span className="text-[10px] font-mono px-2 py-0.5 rounded bg-blue-500/10 text-blue-300 border border-blue-500/20">
          {weight}
        </span>
      </div>
      {accuracy && (
        <div className="text-xs text-slate-300 font-mono">
          Val Accuracy: <span className="font-bold text-emerald-400">{(accuracy * 100).toFixed(1)}%</span>
        </div>
      )}
      <p className="text-xs text-slate-300">{purpose}</p>
      <p className="text-[11px] text-slate-400 italic pt-1 border-t border-slate-800/80">{details}</p>
    </div>
  );
}

function CustomChartTooltip({ active, payload, label }) {
  if (active && payload && payload.length) {
    const data = payload[0].payload;
    return (
      <div className="bg-[#0f172a] border border-slate-700 p-3 rounded-xl shadow-2xl text-xs space-y-1 font-mono">
        <div className="text-slate-400 font-semibold border-b border-slate-800 pb-1 mb-1 font-sans">
          {data.fullDate || data.date}
        </div>
        <div className="flex justify-between gap-4">
          <span className="text-slate-400">Close:</span>
          <span className="text-white font-bold">₹{data.close}</span>
        </div>
        <div className="flex justify-between gap-4">
          <span className="text-slate-400">Open:</span>
          <span className="text-slate-200">₹{data.open}</span>
        </div>
        <div className="flex justify-between gap-4">
          <span className="text-slate-400">High:</span>
          <span className="text-emerald-400">₹{data.high}</span>
        </div>
        <div className="flex justify-between gap-4">
          <span className="text-slate-400">Low:</span>
          <span className="text-rose-400">₹{data.low}</span>
        </div>
        <div className="flex justify-between gap-4">
          <span className="text-slate-400">Volume:</span>
          <span className="text-slate-200">{data.volume ? data.volume.toLocaleString('en-IN') : 0}</span>
        </div>
        {data.sma_20 && (
          <div className="flex justify-between gap-4 text-amber-400">
            <span>SMA 20:</span>
            <span>₹{data.sma_20}</span>
          </div>
        )}
        {data.sma_50 && (
          <div className="flex justify-between gap-4 text-cyan-400">
            <span>SMA 50:</span>
            <span>₹{data.sma_50}</span>
          </div>
        )}
      </div>
    );
  }
  return null;
}
