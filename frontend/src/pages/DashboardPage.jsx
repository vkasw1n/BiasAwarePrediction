import MetricCard from '../components/MetricCard';

export default function DashboardPage({ trainResult }) {
  const bestModel = trainResult?.training?.best_model || 'Not trained';
  const metrics = trainResult?.training?.all_metrics?.[bestModel] || {};

  return (
    <div className="page-grid">
      <h2>Dashboard</h2>
      <div className="metric-grid">
        <MetricCard title="Best Model" value={bestModel} />
        <MetricCard title="Accuracy" value={metrics.accuracy?.toFixed?.(3) || 'N/A'} />
        <MetricCard title="Precision" value={metrics.precision?.toFixed?.(3) || 'N/A'} />
        <MetricCard title="Recall" value={metrics.recall?.toFixed?.(3) || 'N/A'} />
        <MetricCard title="F1" value={metrics.f1?.toFixed?.(3) || 'N/A'} />
      </div>
    </div>
  );
}
