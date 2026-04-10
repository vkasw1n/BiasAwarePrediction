const formatNumber = (value) => {
  const num = Number(value);
  if (!Number.isFinite(num)) return '-';
  return num.toFixed(4);
};

const parseFeatureName = (featureName) => {
  if (!featureName || typeof featureName !== 'string') {
    return { sourceColumn: 'unknown_feature', categoryValue: null };
  }

  if (featureName.startsWith('num__')) {
    return {
      sourceColumn: featureName.replace('num__', ''),
      categoryValue: null,
    };
  }

  if (featureName.startsWith('cat__')) {
    const raw = featureName.replace('cat__', '');
    const firstUnderscore = raw.indexOf('_');
    if (firstUnderscore === -1) {
      return { sourceColumn: raw, categoryValue: null };
    }
    return {
      sourceColumn: raw.slice(0, firstUnderscore),
      categoryValue: raw.slice(firstUnderscore + 1) || null,
    };
  }

  return { sourceColumn: featureName, categoryValue: null };
};

const normalizeItem = (item) => {
  const score = Number(
    item.score ?? item.weight ?? item.contribution ?? item.importance ?? 0
  );

  const effect = item.effect || (score > 0 ? 'increases_risk' : score < 0 ? 'decreases_risk' : 'magnitude_only');
  const parsedFeature = parseFeatureName(item.feature);
  const parsedRule = parseFeatureName(item.feature_rule);
  const sourceColumn =
    item.source_column ||
    parsedFeature.sourceColumn ||
    parsedRule.sourceColumn ||
    item.feature ||
    item.feature_rule ||
    'unknown_feature';

  const categoryValue = item.category_value || parsedFeature.categoryValue || parsedRule.categoryValue || null;

  return {
    sourceColumn,
    categoryValue,
    effect,
    score,
    raw: item,
  };
};

export default function ExplanationPanel({ prediction, explanation }) {
  const localItems = (explanation?.local_explanation || []).map(normalizeItem);
  const inputFeatureItems = explanation?.input_feature_explanation || [];

  const sortedByStrength = [...localItems].sort((a, b) => Math.abs(b.score) - Math.abs(a.score));

  const topColumns = [];
  const seen = new Set();
  for (const item of sortedByStrength) {
    if (!seen.has(item.sourceColumn)) {
      seen.add(item.sourceColumn);
      topColumns.push(item.sourceColumn);
    }
    if (topColumns.length >= 3) break;
  }

  return (
    <div className="card">
      <h3>Explanation Panel</h3>
      {prediction ? (
        <>
          <p>
            <strong>Prediction:</strong> {prediction.prediction_label} ({prediction.crime_risk_probability})
          </p>
          <p><strong>Model:</strong> {prediction.model_used}</p>
        </>
      ) : (
        <p>No prediction yet.</p>
      )}

      <h4>Local Explanation</h4>
      {localItems.length ? (
        <>
          <p>
            <strong>Prediction mainly depends on:</strong>{' '}
            {topColumns.length ? topColumns.join(', ') : 'No dominant columns found'}
          </p>
          <ul className="explanation-list">
            {sortedByStrength.map((item, index) => {
              const effectLabel =
                item.effect === 'increases_risk'
                  ? 'increases risk'
                  : item.effect === 'decreases_risk'
                    ? 'decreases risk'
                    : 'importance only';

              return (
                <li key={index}>
                  <strong>{item.sourceColumn}</strong>
                  {item.categoryValue ? ` (${item.categoryValue})` : ''}: {effectLabel}
                  {` (score: ${formatNumber(item.score)})`}
                </li>
              );
            })}
          </ul>
        </>
      ) : (
        <p>No local explanation yet.</p>
      )}

      <h4>Your Input Field Explanations</h4>
      {inputFeatureItems.length ? (
        <ul className="explanation-list">
          {inputFeatureItems.map((item) => {
            const effectLabel =
              item.effect === 'increases_risk'
                ? 'increases risk'
                : item.effect === 'decreases_risk'
                  ? 'decreases risk'
                  : 'not in top factors';

            return (
              <li key={item.column}>
                <strong>{item.column}</strong>: value = {String(item.input_value ?? 'N/A')}, {effectLabel}
                {` (score: ${formatNumber(item.score)})`}
              </li>
            );
          })}
        </ul>
      ) : (
        <p>Input-wise explanations are not available yet.</p>
      )}
    </div>
  );
}
