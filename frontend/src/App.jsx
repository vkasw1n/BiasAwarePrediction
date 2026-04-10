import { NavLink, Route, Routes } from 'react-router-dom';
import { useEffect, useState } from 'react';
import DashboardPage from './pages/DashboardPage';
import PredictionPage from './pages/PredictionPage';
import MetricsPage from './pages/MetricsPage';
import { trainModel, predictRisk, getPredictionOptions } from './api';

const TRAINING_ROW_OPTIONS = [
  { value: '30000', label: 'Fast (30,000 rows)' },
  { value: '50000', label: 'Balanced (50,000 rows)' },
  { value: '0', label: 'Full Dataset' },
  { value: 'custom', label: 'Custom' },
];

export default function App() {
  const [trainResult, setTrainResult] = useState(null);
  const [predictionResult, setPredictionResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [predictionOptions, setPredictionOptions] = useState(null);
  const [selectedTrainingRows, setSelectedTrainingRows] = useState('30000');
  const [customTrainingRows, setCustomTrainingRows] = useState('30000');

  useEffect(() => {
    getPredictionOptions()
      .then((response) => {
        setPredictionOptions(response.data);
      })
      .catch((error) => {
        console.error("Failed to load prediction options:", error);
      });
  }, []);

  const handleTrain = async () => {
    const customValue = Number.parseInt(customTrainingRows, 10);
    const resolvedMaxRows = selectedTrainingRows === 'custom'
      ? (Number.isFinite(customValue) && customValue > 0 ? customValue : null)
      : Number.parseInt(selectedTrainingRows, 10);

    if (selectedTrainingRows === 'custom' && resolvedMaxRows === null) {
      window.alert('Enter a valid custom row count greater than 0.');
      return;
    }

    try {
      setLoading(true);
      const response = await trainModel({ max_training_rows: resolvedMaxRows });
      setTrainResult(response.data);
    } catch (error) {
      window.alert(error.response?.data?.error || error.message);
    } finally {
      setLoading(false);
    }
  };

  const handlePredict = async (input) => {
    try {
      const response = await predictRisk(input);
      setPredictionResult(response.data);
    } catch (error) {
      window.alert(error.response?.data?.error || error.message);
    }
  };

  return (
    <div className="app-shell">
      <header>
        <h1>Crime Risk Prediction System</h1>
        <div className="train-controls">
          <label htmlFor="train-row-option">Training rows</label>
          <select
            id="train-row-option"
            value={selectedTrainingRows}
            onChange={(e) => setSelectedTrainingRows(e.target.value)}
            disabled={loading}
          >
            {TRAINING_ROW_OPTIONS.map((option) => (
              <option key={option.value} value={option.value}>
                {option.label}
              </option>
            ))}
          </select>

          {selectedTrainingRows === 'custom' ? (
            <input
              type="number"
              min="1"
              step="1"
              value={customTrainingRows}
              onChange={(e) => setCustomTrainingRows(e.target.value)}
              placeholder="Rows"
              disabled={loading}
            />
          ) : null}

          <button onClick={handleTrain} disabled={loading}>
            {loading ? 'Training...' : 'Train Model'}
          </button>
        </div>
      </header>

      <nav>
        <NavLink to="/">Dashboard</NavLink>
        <NavLink to="/prediction">Prediction Charts</NavLink>
        <NavLink to="/metrics">Model Metrics</NavLink>
      </nav>

      <main>
        <Routes>
          <Route path="/" element={<DashboardPage trainResult={trainResult} />} />
          <Route
            path="/prediction"
            element={<PredictionPage onPredict={handlePredict} predictionResult={predictionResult} predictionOptions={predictionOptions} />}
          />
          <Route path="/metrics" element={<MetricsPage trainResult={trainResult} />} />
        </Routes>
      </main>
    </div>
  );
}
