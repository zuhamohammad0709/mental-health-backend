require('dotenv').config();
const express = require('express');
const cors = require('cors');
const { HfInference } = require('@huggingface/inference');
const app = express();

app.use(cors());
app.use(express.json());

const hf = new HfInference(process.env.HF_TOKEN);
app.post('/api/analyze-sentiment', async (req, res) => {
  const { text } = req.body;
  if (!text) return res.status(400).json({ error: 'No text provided' });

  try {
    const result = await hf.textClassification({
      model: 'distilbert-base-uncased-finetuned-sst-2-english',
      inputs: text
    });

    console.log('HF result:', JSON.stringify(result));

    let best;
    // Handle different shapes safely
    if (Array.isArray(result)) {
      if (Array.isArray(result[0])) {
        best = result[0][0];
      } else {
        best = result[0];
      }
    }

    if (!best || !best.label) {
      return res.status(500).json({ error: 'Unexpected HF response', raw: result });
    }

    res.json({ label: best.label, score: best.score });
  } catch (error) {
    console.error('HF error:', error);
    res.status(500).json({ error: 'Analysis failed - check token or model' });
  }
});

app.post('/api/phq9-score', (req, res) => {
  const { answers } = req.body;
  if (!answers || answers.length !== 9) return res.status(400).json({ error: 'Need 9 answers (0-3)' });
  
  const total = answers.reduce((a, b) => Number(a) + Number(b), 0);
  const risk = total < 5 ? 'None' : total < 10 ? 'Mild' : total < 15 ? 'Moderate' : 'Severe';
  res.json({ score: total, risk, message: `PHQ-9: ${risk} depression risk` });
});

app.get('/', (req, res) => res.send('Mental Health API Ready! POST to /api/analyze-sentiment or /api/phq9-score'));

const PORT = process.env.PORT || 5000;
app.listen(PORT, () => {
  console.log(`🚀 Backend running on port ${PORT}`);
});


