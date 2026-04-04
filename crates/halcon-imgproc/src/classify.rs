//! Machine learning classifiers for defect detection and part sorting.
//!
//! Provides KNN and MLP classifiers that operate on feature vectors
//! (shape features, gray value features, texture features) extracted from regions.

use halcon_core::error::{HResult, HalconError};
use serde::{Deserialize, Serialize};

// ---------------------------------------------------------------------------
// Common types
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
struct TrainingSample {
    features: Vec<f64>,
    class_id: u32,
}

/// Result of a classification operation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClassificationResult {
    pub class_id: u32,
    pub confidence: f64,
}

// ---------------------------------------------------------------------------
// KNN Classifier
// ---------------------------------------------------------------------------

/// K-Nearest Neighbors classifier.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClassifierKnn {
    k: usize,
    samples: Vec<TrainingSample>,
}

impl ClassifierKnn {
    /// Create a new KNN classifier with the given `k`.
    pub fn new(k: usize) -> Self {
        Self {
            k,
            samples: Vec::new(),
        }
    }

    /// Add a single training sample.
    pub fn train(&mut self, features: &[f64], class_id: u32) {
        self.samples.push(TrainingSample {
            features: features.to_vec(),
            class_id,
        });
    }

    /// Add multiple training samples at once.
    pub fn train_batch(&mut self, samples: &[(Vec<f64>, u32)]) {
        for (features, class_id) in samples {
            self.samples.push(TrainingSample {
                features: features.clone(),
                class_id: *class_id,
            });
        }
    }

    /// Classify the given feature vector using KNN with Euclidean distance.
    pub fn classify(&self, features: &[f64]) -> HResult<ClassificationResult> {
        if self.samples.is_empty() {
            return Err(HalconError::InvalidParameter(
                "KNN classifier has no training samples".into(),
            ));
        }

        // Compute distances to all training samples
        let mut distances: Vec<(f64, u32)> = self
            .samples
            .iter()
            .map(|s| {
                let dist = euclidean_distance(features, &s.features);
                (dist, s.class_id)
            })
            .collect();

        // Sort by distance (ascending)
        distances.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));

        // Take k nearest neighbors
        let k = self.k.min(distances.len());
        let neighbors = &distances[..k];

        // Count votes per class
        let mut votes: std::collections::HashMap<u32, usize> = std::collections::HashMap::new();
        for &(_, class_id) in neighbors {
            *votes.entry(class_id).or_insert(0) += 1;
        }

        // Find class with most votes (tie-break by smallest class_id for determinism)
        let (&best_class, &best_count) = votes
            .iter()
            .max_by(|&(&class_a, &count_a), &(&class_b, &count_b)| {
                count_a.cmp(&count_b).then_with(|| class_b.cmp(&class_a))
            })
            .unwrap(); // safe: k >= 1

        let confidence = best_count as f64 / k as f64;

        Ok(ClassificationResult {
            class_id: best_class,
            confidence,
        })
    }

    /// Remove all training data.
    pub fn clear(&mut self) {
        self.samples.clear();
    }
}

fn euclidean_distance(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y) * (x - y))
        .sum::<f64>()
        .sqrt()
}

// ---------------------------------------------------------------------------
// MLP Classifier
// ---------------------------------------------------------------------------

/// Simple feedforward Multi-Layer Perceptron classifier.
///
/// Architecture: input -> single hidden layer (sigmoid) -> output (sigmoid).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClassifierMlp {
    weights_ih: Vec<Vec<f64>>, // [num_hidden][num_inputs]
    weights_ho: Vec<Vec<f64>>, // [num_classes][num_hidden]
    bias_h: Vec<f64>,         // [num_hidden]
    bias_o: Vec<f64>,         // [num_classes]
    num_inputs: usize,
    num_hidden: usize,
    num_classes: usize,
    learning_rate: f64,
}

/// Sigmoid activation function.
fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

/// Derivative of sigmoid given the sigmoid output value.
fn sigmoid_derivative(sigmoid_output: f64) -> f64 {
    sigmoid_output * (1.0 - sigmoid_output)
}

impl ClassifierMlp {
    /// Create a new MLP classifier with deterministic weight initialization.
    ///
    /// Uses a simple linear congruential generator (LCG) seeded deterministically
    /// so that results are reproducible without requiring an external random crate.
    pub fn new(
        num_inputs: usize,
        num_hidden: usize,
        num_classes: usize,
        learning_rate: f64,
    ) -> Self {
        // Simple LCG for deterministic pseudo-random initialization
        let mut seed: u64 = 42;
        let mut next_rand = || -> f64 {
            // LCG parameters (Numerical Recipes)
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            // Map to [-1, 1] range, then scale by He-like factor
            let raw = ((seed >> 33) as f64) / (u32::MAX as f64) * 2.0 - 1.0;
            raw
        };

        // He-like initialization scale factors
        let scale_ih = (2.0 / num_inputs as f64).sqrt();
        let scale_ho = (2.0 / num_hidden as f64).sqrt();

        let weights_ih: Vec<Vec<f64>> = (0..num_hidden)
            .map(|_| (0..num_inputs).map(|_| next_rand() * scale_ih).collect())
            .collect();

        let weights_ho: Vec<Vec<f64>> = (0..num_classes)
            .map(|_| (0..num_hidden).map(|_| next_rand() * scale_ho).collect())
            .collect();

        let bias_h = vec![0.0; num_hidden];
        let bias_o = vec![0.0; num_classes];

        Self {
            weights_ih,
            weights_ho,
            bias_h,
            bias_o,
            num_inputs,
            num_hidden,
            num_classes,
            learning_rate,
        }
    }

    /// Perform a forward pass and return (hidden_outputs, final_outputs).
    fn forward(&self, features: &[f64]) -> (Vec<f64>, Vec<f64>) {
        // Hidden layer
        let mut hidden = vec![0.0; self.num_hidden];
        for i in 0..self.num_hidden {
            let mut sum = self.bias_h[i];
            for j in 0..self.num_inputs {
                sum += self.weights_ih[i][j] * features[j];
            }
            hidden[i] = sigmoid(sum);
        }

        // Output layer
        let mut outputs = vec![0.0; self.num_classes];
        for i in 0..self.num_classes {
            let mut sum = self.bias_o[i];
            for j in 0..self.num_hidden {
                sum += self.weights_ho[i][j] * hidden[j];
            }
            outputs[i] = sigmoid(sum);
        }

        (hidden, outputs)
    }

    /// Train on a single sample (forward + backprop). Returns the loss (MSE).
    pub fn train(&mut self, features: &[f64], class_id: u32) -> HResult<f64> {
        if features.len() != self.num_inputs {
            return Err(HalconError::InvalidParameter(format!(
                "Expected {} input features, got {}",
                self.num_inputs,
                features.len()
            )));
        }
        if class_id as usize >= self.num_classes {
            return Err(HalconError::InvalidParameter(format!(
                "class_id {} out of range [0, {})",
                class_id, self.num_classes
            )));
        }

        // Forward pass
        let (hidden, outputs) = self.forward(features);

        // Target: one-hot encoding
        let mut target = vec![0.0; self.num_classes];
        target[class_id as usize] = 1.0;

        // Compute output errors (delta_o)
        let mut delta_o = vec![0.0; self.num_classes];
        let mut loss = 0.0;
        for i in 0..self.num_classes {
            let error = target[i] - outputs[i];
            loss += error * error;
            delta_o[i] = error * sigmoid_derivative(outputs[i]);
        }
        loss /= self.num_classes as f64;

        // Compute hidden errors (delta_h)
        let mut delta_h = vec![0.0; self.num_hidden];
        for j in 0..self.num_hidden {
            let mut error = 0.0;
            for i in 0..self.num_classes {
                error += delta_o[i] * self.weights_ho[i][j];
            }
            delta_h[j] = error * sigmoid_derivative(hidden[j]);
        }

        // Update weights: output layer
        for i in 0..self.num_classes {
            for j in 0..self.num_hidden {
                self.weights_ho[i][j] += self.learning_rate * delta_o[i] * hidden[j];
            }
            self.bias_o[i] += self.learning_rate * delta_o[i];
        }

        // Update weights: hidden layer
        for i in 0..self.num_hidden {
            for j in 0..self.num_inputs {
                self.weights_ih[i][j] += self.learning_rate * delta_h[i] * features[j];
            }
            self.bias_h[i] += self.learning_rate * delta_h[i];
        }

        Ok(loss)
    }

    /// Train on all samples once and return the average loss.
    pub fn train_epoch(&mut self, samples: &[(Vec<f64>, u32)]) -> HResult<f64> {
        if samples.is_empty() {
            return Err(HalconError::InvalidParameter(
                "No training samples provided".into(),
            ));
        }

        let mut total_loss = 0.0;
        for (features, class_id) in samples {
            total_loss += self.train(features, *class_id)?;
        }

        Ok(total_loss / samples.len() as f64)
    }

    /// Classify the given feature vector (forward pass only).
    pub fn classify(&self, features: &[f64]) -> HResult<ClassificationResult> {
        if features.len() != self.num_inputs {
            return Err(HalconError::InvalidParameter(format!(
                "Expected {} input features, got {}",
                self.num_inputs,
                features.len()
            )));
        }

        let (_, outputs) = self.forward(features);

        // Find class with highest output
        let (best_class, &best_val) = outputs
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
            .unwrap(); // safe: num_classes >= 1

        // Confidence: normalize best output by sum of all outputs (softmax-like)
        let sum: f64 = outputs.iter().sum();
        let confidence = if sum > 0.0 {
            best_val / sum
        } else {
            1.0 / self.num_classes as f64
        };

        Ok(ClassificationResult {
            class_id: best_class as u32,
            confidence,
        })
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    // --- KNN Tests ---

    #[test]
    fn test_knn_simple_classification() {
        let mut knn = ClassifierKnn::new(3);

        // Class 0: cluster around (0, 0)
        knn.train(&[0.0, 0.1], 0);
        knn.train(&[0.1, 0.0], 0);
        knn.train(&[-0.1, 0.1], 0);
        knn.train(&[0.0, -0.1], 0);

        // Class 1: cluster around (5, 5)
        knn.train(&[5.0, 5.1], 1);
        knn.train(&[5.1, 5.0], 1);
        knn.train(&[4.9, 5.1], 1);
        knn.train(&[5.0, 4.9], 1);

        let result = knn.classify(&[0.05, 0.05]).unwrap();
        assert_eq!(result.class_id, 0);
        assert!((result.confidence - 1.0).abs() < 1e-9);

        let result = knn.classify(&[5.05, 5.05]).unwrap();
        assert_eq!(result.class_id, 1);
        assert!((result.confidence - 1.0).abs() < 1e-9);
    }

    #[test]
    fn test_knn_k1_vs_k3() {
        let mut knn1 = ClassifierKnn::new(1);
        let mut knn3 = ClassifierKnn::new(3);

        // Single outlier of class 0 at (3, 3), surrounded by class 1
        let samples = vec![
            (vec![3.0, 3.0], 0u32),
            (vec![3.1, 3.1], 1),
            (vec![2.9, 3.1], 1),
            (vec![3.1, 2.9], 1),
        ];
        knn1.train_batch(&samples);
        knn3.train_batch(&samples);

        // Query exactly at the outlier: k=1 should pick class 0, k=3 should pick class 1
        let r1 = knn1.classify(&[3.0, 3.0]).unwrap();
        assert_eq!(r1.class_id, 0);

        let r3 = knn3.classify(&[3.0, 3.0]).unwrap();
        assert_eq!(r3.class_id, 1);
    }

    #[test]
    fn test_knn_empty_error() {
        let knn = ClassifierKnn::new(3);
        assert!(knn.classify(&[1.0, 2.0]).is_err());
    }

    #[test]
    fn test_knn_clear() {
        let mut knn = ClassifierKnn::new(1);
        knn.train(&[1.0], 0);
        assert!(knn.classify(&[1.0]).is_ok());
        knn.clear();
        assert!(knn.classify(&[1.0]).is_err());
    }

    // --- MLP Tests ---

    #[test]
    fn test_mlp_xor() {
        // XOR problem: 2 inputs, 4 hidden, 2 outputs
        let mut mlp = ClassifierMlp::new(2, 8, 2, 2.0);

        let samples = vec![
            (vec![0.0, 0.0], 0u32),
            (vec![0.0, 1.0], 1),
            (vec![1.0, 0.0], 1),
            (vec![1.0, 1.0], 0),
        ];

        // Train for many epochs
        let mut last_loss = f64::MAX;
        for _ in 0..5000 {
            last_loss = mlp.train_epoch(&samples).unwrap();
        }

        // Loss should have decreased significantly
        assert!(
            last_loss < 0.05,
            "XOR loss should be small, got {}",
            last_loss
        );

        // Verify classifications
        assert_eq!(mlp.classify(&[0.0, 0.0]).unwrap().class_id, 0);
        assert_eq!(mlp.classify(&[0.0, 1.0]).unwrap().class_id, 1);
        assert_eq!(mlp.classify(&[1.0, 0.0]).unwrap().class_id, 1);
        assert_eq!(mlp.classify(&[1.0, 1.0]).unwrap().class_id, 0);
    }

    #[test]
    fn test_mlp_linearly_separable() {
        // 2 inputs, 4 hidden, 2 classes
        let mut mlp = ClassifierMlp::new(2, 4, 2, 1.0);

        let samples = vec![
            (vec![0.0, 0.0], 0u32),
            (vec![0.1, 0.2], 0),
            (vec![0.2, 0.1], 0),
            (vec![0.8, 0.9], 1),
            (vec![0.9, 0.8], 1),
            (vec![1.0, 1.0], 1),
        ];

        for _ in 0..1000 {
            mlp.train_epoch(&samples).unwrap();
        }

        assert_eq!(mlp.classify(&[0.05, 0.05]).unwrap().class_id, 0);
        assert_eq!(mlp.classify(&[0.95, 0.95]).unwrap().class_id, 1);
    }

    #[test]
    fn test_mlp_input_validation() {
        let mut mlp = ClassifierMlp::new(2, 4, 2, 0.5);

        // Wrong number of features
        assert!(mlp.train(&[1.0], 0).is_err());
        assert!(mlp.classify(&[1.0, 2.0, 3.0]).is_err());

        // Invalid class_id
        assert!(mlp.train(&[1.0, 2.0], 5).is_err());
    }

    // --- Serialization Tests ---

    #[test]
    fn test_knn_serialization_roundtrip() {
        let mut knn = ClassifierKnn::new(5);
        knn.train(&[1.0, 2.0, 3.0], 0);
        knn.train(&[4.0, 5.0, 6.0], 1);

        let json = serde_json::to_string(&knn).unwrap();
        let restored: ClassifierKnn = serde_json::from_str(&json).unwrap();

        let r1 = knn.classify(&[1.0, 2.0, 3.0]).unwrap();
        let r2 = restored.classify(&[1.0, 2.0, 3.0]).unwrap();
        assert_eq!(r1.class_id, r2.class_id);
        assert!((r1.confidence - r2.confidence).abs() < 1e-9);
    }

    #[test]
    fn test_mlp_serialization_roundtrip() {
        let mut mlp = ClassifierMlp::new(2, 4, 2, 0.5);

        // Train a bit so weights are non-trivial
        let _ = mlp.train(&[0.5, 0.5], 0);
        let _ = mlp.train(&[0.1, 0.9], 1);

        let json = serde_json::to_string(&mlp).unwrap();
        let restored: ClassifierMlp = serde_json::from_str(&json).unwrap();

        let r1 = mlp.classify(&[0.3, 0.7]).unwrap();
        let r2 = restored.classify(&[0.3, 0.7]).unwrap();
        assert_eq!(r1.class_id, r2.class_id);
        assert!((r1.confidence - r2.confidence).abs() < 1e-9);
    }
}
