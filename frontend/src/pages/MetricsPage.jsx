import { LineChart, Line, XAxis, YAxis, Tooltip, CartesianGrid, Legend, ResponsiveContainer } from 'recharts';

export default function MetricsPage({ trainResult }) {
  const metricsMap = trainResult?.training?.all_metrics || {};
  const data = Object.entries(metricsMap).map(([name, m]) => ({
    model: name,
    accuracy: m.accuracy,
    precision: m.precision,
    recall: m.recall,
    f1: m.f1,
  }));

  return (
    <div className="card">
      <h3>Model Metrics</h3>
      {!data.length ? (
        <p>Train the model to view metrics.</p>
      ) : (
        <div style={{ width: '100%', height: 320 }}>
          <ResponsiveContainer>
            <LineChart data={data}>
              <CartesianGrid strokeDasharray="3 3" />
              <XAxis dataKey="model" />
              <YAxis domain={[0, 1]} />
              <Tooltip />
              <Legend />
              <Line type="monotone" dataKey="accuracy" stroke="#8884d8" />
              <Line type="monotone" dataKey="precision" stroke="#82ca9d" />
              <Line type="monotone" dataKey="recall" stroke="#ffc658" />
              <Line type="monotone" dataKey="f1" stroke="#ff7300" />
            </LineChart>
          </ResponsiveContainer>
        </div>
      )}
    </div>
  );
}
