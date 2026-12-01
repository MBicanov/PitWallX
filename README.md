# 🏎️ PitWallX – F1 Race Strategy Dashboard

![Streamlit](https://img.shields.io/badge/Framework-Streamlit-red?logo=streamlit)
![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python)
![FastF1](https://img.shields.io/badge/Data-FastF1-green)
![License](https://img.shields.io/badge/License-MIT-lightgrey)

---

## 📖 Overview
**PitWallX** is an interactive **F1 race strategy dashboard** built with **Streamlit** and powered by **FastF1**.  
It simulates the work of a race strategy team, providing tools for telemetry analysis, tyre modeling, lap comparisons, ERS deployment planning, and strategic “what-if” simulations.  

PitWallX is perfect for:
- **Sim racing engineers** practicing strategy calls  
- **F1 fans** who want to go deeper than TV graphics  
- **Data scientists & devs** exploring FastF1 telemetry  

---

## ✨ Features
- ⚡ **FastF1 Integration** – Pull real F1 race, quali, and practice data directly from the timing feed  
- 🏎️ **Lap Comparison Tool** – Overlay two drivers’ telemetry, sector times, and deltas  
- 🛞 **Tyre Degradation Models** – Estimate stint life, performance drop-off, and rivals’ strategies  
- 🔋 **ERS Strategy Table** – Suggest where to deploy vs recharge across straights & braking zones  
- 🗺️ **Track Maps with Labels** – Corners, sectors, and recommended ERS deployment zones  
- 🧭 **Decision Flow Trees** – "If-this-then-that" diagrams for pit timing and tyre choice  
- 📊 **What-If Playbook** – Simulate Safety Car, undercuts/overcuts, or alternate tyre strategies  
- 📄 **PDF Export** – Branded reports including track maps, tables, graphs, and race notes  
- 📦 **Sample Data Included** – Explore without FastF1 cache setup  

---

## 📊 Example Outputs
![Screenshot](https://github.com/BicNasty/PitWallX/blob/main/Screenshot%202025-08-18%20162852.png)
![Screenshot](https://github.com/BicNasty/PitWallX/blob/main/Screenshot%202025-08-18%20162911.png)
![Screenshot](https://github.com/BicNasty/PitWallX/blob/main/Screenshot%202025-08-18%20162925.png)
---

## 🚀 Getting Started

### 1️⃣ Clone the repository
```bash
git clone https://github.com/MBicanov/PitWallX.git
cd PitWallX
```

```bash
python -m pip install -r requirements.txt
python -m streamlit run PitWallX_streamlit_app.py
```

## Race strategy replay

Select **Built-in samples → Monza**, choose a target driver in the sidebar, and open
**Race strategy replay**. The bundled Monza timing is synthetic. For historical
replay, select **FastF1 → Race (R)** and fetch the 2025 Italian Grand Prix or the
2022 Hungarian Grand Prix. For uncached data, sign in on the Streamlit host using
[FastF1's F1TV authentication instructions](https://github.com/theOehrly/Fast-F1/blob/main/docs/api_reference/accounts_auth.rst).

The replay compares boxing now, boxing next lap, and extending before boxing.
It uses only timing available by the target driver's selected lap crossing.
FastF1 supplies tyre age and elapsed timing, and the model uses clean green laps
to estimate current pace and wear. With a basic CSV, it infers tyre age from
compound changes and sums contiguous lap times for a race clock. Same-compound
stops cannot be inferred from those four CSV fields.

The percentile columns show simulated time gained versus extending. These are
scenario ranges without historical calibration. Rejoin rank is a lap-end
projection among cars with usable timing and pace estimates. Rivals are assumed
to stay out, and Green, VSC, and Safety Car are separate effective pit-loss
scenarios. The break-even traffic loss is the median extra time the box-now
plan can afford before the extend plan becomes faster. The replay compares
timing for a single stop over the selected horizon and leaves tyre allocation
and race-distance legality to the user.

Set `OPENAI_API_KEY` on the Streamlit host to enable the optional GPT-6.2 Sol
debrief. Clicking **Generate strategy debrief** sends the chosen decision
summary and assumptions to OpenAI. The replay runs offline with the built-in
samples without an API key.
