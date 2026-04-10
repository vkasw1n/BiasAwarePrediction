import PredictionForm from '../components/PredictionForm';
import ExplanationPanel from '../components/ExplanationPanel';

export default function PredictionPage({ onPredict, predictionResult, predictionOptions }) {
  return (
    <div className="page-grid">
      <h2>Prediction Charts & Explainability</h2>
      <PredictionForm onSubmit={onPredict} predictionOptions={predictionOptions} />
      <ExplanationPanel
        prediction={predictionResult?.prediction}
        explanation={predictionResult?.explanation}
      />
    </div>
  );
}
