Freqtrade Strategy Portfolio

This repository contains a collection of quantitative trading strategies developed for cryptocurrency markets using Freqtrade, an open-source, Python-based algorithmic trading framework.
The strategies demonstrate multiple trading paradigms—including CTA breakout, trend following, and cross-exchange arbitrage—suitable for backtesting, research, and interview portfolio presentation.

Repository Structure
freqtrade-strategy-portfolio/
 ├── strategies/
 │    ├── arbitrage.py
 │    ├── cta_aggressive_breakout.py
 │    ├── trend_breakout.py
 │    └── sample_strategy.py
 ├── README.md
 └── .gitignore

Strategy Overview

1. CTA Aggressive Breakout Strategy

cta_aggressive_breakout.py
	•	Inspired by Commodity Trading Advisor (CTA) breakout models
	•	Uses Donchian channel or high-low breakout signals
	•	ATR-based trailing stoploss & volatility filtering
	•	Momentum + volume confirmation
	•	Suitable for strong-trend markets (BTC/ETH futures, alt L1s)

High trend-capture capability
Clear entry/exit logic
Designed for interview-ready explanation

2. Trend Breakout Strategy

trend_breakout.py
	•	Medium-term trend-following logic
	•	Moving-average direction + volatility expansion
	•	Supports configurable stoploss, ROI, trailing features
	•	More conservative than CTA aggressive version

Good baseline strategy for benchmarking

3. Arbitrage Strategy

arbitrage.py
	•	Framework template for price-spread arbitrage
	•	Designed for simulated backtesting or execution engine extension
	•	Useful for demonstrating market microstructure understanding

Not executable without custom data/exchange routing

4. Sample Strategy (Freqtrade default)

sample_strategy.py
	•	Included for reference only
	•	Helps compare custom strategies vs. original starter template

How to Use

1️⃣ Install Freqtrade

pip install freqtrade

or

curl -s https://install.freqtrade.io | bash

2️⃣ Clone Repository

git clone https://github.com/yukai1625/freqtrade-strategy-portfolio.git
cd freqtrade-strategy-portfolio


3️⃣ Run Backtesting

freqtrade backtesting \
    --strategy CTAAggressiveBreakout \
    --timerange 20230101-20241231


4️⃣ Hyperparameter Optimization (Optional)

freqtrade hyperopt \
    --strategy CTAAggressiveBreakout \
    --spaces roi stoploss trailing


Recommended Markets & Timeframes

Strategy	Optimal Timeframe	Suggested Assets
CTA Aggressive Breakout	1h / 4h	BTC, ETH, trend-strong alts
Trend Breakout	1h	Large-cap majors
Arbitrage	tick/minute	multi-exchange pairs
Sample Strategy	testing only	—

Goals of This Repository

Demonstrate quant strategy development capability
Showcase research-driven trading logic
Provide clean, modular, interview-friendly code
Serve as a foundation for future extensions

Disclaimer
	•	These strategies are for educational & research purposes only
	•	Past performance does not guarantee future results
	•	Live deployment requires proper risk management, execution engine, and exchange evaluation


Contact / Collaboration

If you’re a recruiter, hiring manager, quant researcher, or crypto fund developer and would like to discuss strategy logic, model improvements, execution infra, or internships—feel free to connect via GitHub or email.

