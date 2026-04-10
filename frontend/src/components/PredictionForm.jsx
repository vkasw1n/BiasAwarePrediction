import { useState } from 'react';

const defaultInput = {
  agency_type: 'Municipal Police',
  city: 'Chicago',
  state: 'Illinois',
  year: 2014,
  month: 'July',
  incident: 1,
  crime_type: 'Murder or Manslaughter',
  victim_age: 32,
  relationship: 'Acquaintance',
  weapon: 'Handgun',
  victim_count: 1,
  perpetrator_count: 1,
};

export default function PredictionForm({ onSubmit, predictionOptions }) {
  const [form, setForm] = useState(defaultInput);

  const handleChange = (field, value) => {
    setForm((prev) => ({ ...prev, [field]: value }));
  };

  const submit = (e) => {
    e.preventDefault();
    onSubmit(form);
  };

  const categoricalOptions = predictionOptions?.categorical_options || {};
  const numericDefaults = predictionOptions?.numeric_defaults || {};

  return (
    <form className="card form-grid" onSubmit={submit}>
      {Object.entries(form).map(([key, value]) => {
        const hasOptions = categoricalOptions[key];
        const isNumeric = numericDefaults[key];

        if (hasOptions) {
          return (
            <label key={key} className="form-item">
              <span>{key}</span>
              <select
                value={value}
                onChange={(e) => handleChange(key, e.target.value)}
              >
                {hasOptions.map((opt) => (
                  <option key={opt} value={opt}>
                    {opt}
                  </option>
                ))}
              </select>
            </label>
          );
        }

        if (isNumeric) {
          return (
            <label key={key} className="form-item">
              <span>{key}</span>
              <input
                type="number"
                min={isNumeric.min}
                max={isNumeric.max}
                value={value}
                onChange={(e) => handleChange(key, parseFloat(e.target.value) || value)}
              />
            </label>
          );
        }

        return (
          <label key={key} className="form-item">
            <span>{key}</span>
            <input
              value={value}
              onChange={(e) => handleChange(key, e.target.value)}
            />
          </label>
        );
      })}
      <button type="submit">Predict Risk</button>
    </form>
  );
}
