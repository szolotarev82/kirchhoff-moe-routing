package main

import (
	"compress/gzip"
	"encoding/binary"
	"flag"
	"fmt"
	"io"
	"math"
	"math/rand"
	"net/http"
	"os"
	"path/filepath"
	"time"
)

func softplus(z float64) float64 {
	if z > 20.0 {
		return z
	}
	if z < -20.0 {
		return math.Exp(z)
	}
	return math.Log1p(math.Exp(z))
}

func sigmoid(z float64) float64 {
	if z >= 0 {
		return 1.0 / (1.0 + math.Exp(-z))
	}
	ez := math.Exp(z)
	return ez / (1.0 + ez)
}

type RouterMode int

const (
	ModeSoftmax RouterMode = iota
	ModeSoftmaxAux
	ModeSinkhorn
	ModeKirchhoff
)

type MoELayer struct {
	DIn, DHidden, DOut, NumExperts, TopK, NIters int
	Mode                                         RouterMode

	WGate, GradWGate [][]float64
	W1, GradW1       [][][]float64
	B1, GradB1       [][]float64
	W2, GradW2       [][][]float64
	B2, GradB2       [][]float64
}

func NewMoELayer(dIn, dHidden, dOut, numExperts, topK, nIters int, mode RouterMode, rng *rand.Rand) *MoELayer {
	m := &MoELayer{
		DIn: dIn, DHidden: dHidden, DOut: dOut,
		NumExperts: numExperts, TopK: topK, NIters: nIters, Mode: mode,
		WGate: make([][]float64, numExperts), GradWGate: make([][]float64, numExperts),
		W1: make([][][]float64, numExperts), B1: make([][]float64, numExperts),
		W2: make([][][]float64, numExperts), B2: make([][]float64, numExperts),
		GradW1: make([][][]float64, numExperts), GradB1: make([][]float64, numExperts),
		GradW2: make([][][]float64, numExperts), GradB2: make([][]float64, numExperts),
	}

	sGate := 0.5 / math.Sqrt(float64(dIn))
	s1 := 1.0 / math.Sqrt(float64(dIn))
	s2 := 1.0 / math.Sqrt(float64(dHidden))

	for e := 0; e < numExperts; e++ {
		m.WGate[e] = make([]float64, dIn)
		m.GradWGate[e] = make([]float64, dIn)
		for i := 0; i < dIn; i++ {
			m.WGate[e][i] = rng.NormFloat64() * sGate
		}

		m.W1[e] = make([][]float64, dHidden)
		m.GradW1[e] = make([][]float64, dHidden)
		m.B1[e] = make([]float64, dHidden)
		m.GradB1[e] = make([]float64, dHidden)
		for h := 0; h < dHidden; h++ {
			m.W1[e][h] = make([]float64, dIn)
			m.GradW1[e][h] = make([]float64, dIn)
			for i := 0; i < dIn; i++ {
				m.W1[e][h][i] = rng.NormFloat64() * s1
			}
		}

		m.W2[e] = make([][]float64, dOut)
		m.GradW2[e] = make([][]float64, dOut)
		m.B2[e] = make([]float64, dOut)
		m.GradB2[e] = make([]float64, dOut)
		for o := 0; o < dOut; o++ {
			m.W2[e][o] = make([]float64, dHidden)
			m.GradW2[e][o] = make([]float64, dHidden)
			for h := 0; h < dHidden; h++ {
				m.W2[e][o][h] = rng.NormFloat64() * s2
			}
		}
	}
	return m
}

func (m *MoELayer) ComputeRouting(logits [][]float64) ([][]float64, [][]float64) {
	T := len(logits)
	E := m.NumExperts
	P := make([][]float64, T)
	costs := make([][]float64, T)

	switch m.Mode {
	case ModeSoftmax, ModeSoftmaxAux:
		for t := 0; t < T; t++ {
			P[t] = make([]float64, E)
			maxL := logits[t][0]
			for e := 1; e < E; e++ {
				if logits[t][e] > maxL {
					maxL = logits[t][e]
				}
			}
			sum := 0.0
			for e := 0; e < E; e++ {
				P[t][e] = math.Exp(logits[t][e] - maxL)
				sum += P[t][e]
			}
			for e := 0; e < E; e++ {
				P[t][e] /= sum
			}
		}

	case ModeSinkhorn:
		eps := 0.08
		K := make([][]float64, T)
		for t := 0; t < T; t++ {
			K[t] = make([]float64, E)
			P[t] = make([]float64, E)
			maxL := logits[t][0]
			for e := 1; e < E; e++ {
				if logits[t][e] > maxL {
					maxL = logits[t][e]
				}
			}
			for e := 0; e < E; e++ {
				K[t][e] = math.Exp((logits[t][e] - maxL) / eps)
			}
		}
		u := make([]float64, T)
		v := make([]float64, E)
		for t := 0; t < T; t++ {
			u[t] = 1.0 / float64(T)
		}
		for e := 0; e < E; e++ {
			v[e] = 1.0 / float64(E)
		}
		for iter := 0; iter < m.NIters; iter++ {
			for e := 0; e < E; e++ {
				s := 0.0
				for t := 0; t < T; t++ {
					s += K[t][e] * u[t]
				}
				v[e] = (1.0 / float64(E)) / math.Max(s, 1e-15)
			}
			for t := 0; t < T; t++ {
				s := 0.0
				for e := 0; e < E; e++ {
					s += K[t][e] * v[e]
				}
				u[t] = (1.0 / float64(T)) / math.Max(s, 1e-15)
			}
		}
		for t := 0; t < T; t++ {
			sum := 0.0
			for e := 0; e < E; e++ {
				P[t][e] = u[t] * K[t][e] * v[e] * float64(T)
				sum += P[t][e]
			}
			for e := 0; e < E; e++ {
				P[t][e] /= math.Max(sum, 1e-15)
			}
		}

	case ModeKirchhoff:
		for t := 0; t < T; t++ {
			P[t] = make([]float64, E)
			costs[t] = make([]float64, E)
			for e := 0; e < E; e++ {
				costs[t][e] = softplus(-logits[t][e]) + 1e-3
			}
		}
		lam := make([]float64, E)
		for e := 0; e < E; e++ {
			lam[e] = 1.0
		}
		targetLoad := float64(T) / float64(E)
		for iter := 0; iter < m.NIters; iter++ {
			load := make([]float64, E)
			for t := 0; t < T; t++ {
				sumG := 0.0
				for e := 0; e < E; e++ {
					g := 1.0 / (lam[e] * costs[t][e])
					P[t][e] = g
					sumG += g
				}
				invSum := 1.0 / sumG
				for e := 0; e < E; e++ {
					P[t][e] *= invSum
					load[e] += P[t][e]
				}
			}
			for e := 0; e < E; e++ {
				rel := math.Max(1e-4, load[e]/targetLoad)
				lam[e] *= math.Pow(rel, 0.75)
			}
		}
	}
	return P, costs
}
func (m *MoELayer) ForwardAndBackward(X, Y [][]float64, train bool) (float64, [][]float64, float64) {
	T := len(X)
	E := m.NumExperts

	logits := make([][]float64, T)
	for t := 0; t < T; t++ {
		logits[t] = make([]float64, E)
		for e := 0; e < E; e++ {
			dot := 0.0
			for i := 0; i < m.DIn; i++ {
				dot += X[t][i] * m.WGate[e][i]
			}
			logits[t][e] = dot
		}
	}

	P, costs := m.ComputeRouting(logits)

	mask := make([][]bool, T)
	weights := make([][]float64, T)
	for t := 0; t < T; t++ {
		mask[t] = make([]bool, E)
		weights[t] = make([]float64, E)
		for k := 0; k < m.TopK; k++ {
			bestE := -1
			bestVal := -1.0
			for e := 0; e < E; e++ {
				if !mask[t][e] && P[t][e] > bestVal {
					bestVal = P[t][e]
					bestE = e
				}
			}
			if bestE != -1 {
				mask[t][bestE] = true
			}
		}
		sumTop := 0.0
		for e := 0; e < E; e++ {
			if mask[t][e] {
				sumTop += P[t][e]
			}
		}
		for e := 0; e < E; e++ {
			if mask[t][e] {
				weights[t][e] = P[t][e] / math.Max(sumTop, 1e-15)
			}
		}
	}

	capacity := 1.25 * (float64(T) * float64(m.TopK) / float64(E))
	usedCap := make([]float64, E)
	totalAssignments := float64(T * m.TopK)
	droppedAssignments := 0.0

	for t := 0; t < T; t++ {
		for e := 0; e < E; e++ {
			if mask[t][e] {
				if usedCap[e]+1.0 > capacity {
					weights[t][e] = 0.0
					mask[t][e] = false
					droppedAssignments += 1.0
				} else {
					usedCap[e] += 1.0
				}
			}
		}
	}
	dropPct := 100.0 * droppedAssignments / totalAssignments

	hidden := make([][][]float64, T)
	expOut := make([][][]float64, T)
	pred := make([][]float64, T)
	mseLoss := 0.0

	for t := 0; t < T; t++ {
		hidden[t] = make([][]float64, E)
		expOut[t] = make([][]float64, E)
		pred[t] = make([]float64, m.DOut)

		for e := 0; e < E; e++ {
			if !mask[t][e] {
				continue
			}
			hidden[t][e] = make([]float64, m.DHidden)
			expOut[t][e] = make([]float64, m.DOut)
			for h := 0; h < m.DHidden; h++ {
				s := m.B1[e][h]
				for i := 0; i < m.DIn; i++ {
					s += m.W1[e][h][i] * X[t][i]
				}
				hidden[t][e][h] = math.Tanh(s)
			}
			for o := 0; o < m.DOut; o++ {
				s := m.B2[e][o]
				for h := 0; h < m.DHidden; h++ {
					s += m.W2[e][o][h] * hidden[t][e][h]
				}
				expOut[t][e][o] = s
				pred[t][o] += weights[t][e] * s
			}
		}
		for o := 0; o < m.DOut; o++ {
			diff := pred[t][o] - Y[t][o]
			mseLoss += diff * diff
		}
	}
	mseLoss /= float64(T * m.DOut)

	if !train {
		return mseLoss, P, dropPct
	}

	for e := 0; e < E; e++ {
		for i := 0; i < m.DIn; i++ {
			m.GradWGate[e][i] = 0.0
		}
		for h := 0; h < m.DHidden; h++ {
			m.GradB1[e][h] = 0.0
			for i := 0; i < m.DIn; i++ {
				m.GradW1[e][h][i] = 0.0
			}
		}
		for o := 0; o < m.DOut; o++ {
			m.GradB2[e][o] = 0.0
			for h := 0; h < m.DHidden; h++ {
				m.GradW2[e][o][h] = 0.0
			}
		}
	}

	expertAvgP := make([]float64, E)
	if m.Mode == ModeSoftmaxAux {
		for t := 0; t < T; t++ {
			for e := 0; e < E; e++ {
				expertAvgP[e] += P[t][e] / float64(T)
			}
		}
	}

	scaleLoss := 2.0 / float64(T*m.DOut)
	for t := 0; t < T; t++ {
		dPred := make([]float64, m.DOut)
		for o := 0; o < m.DOut; o++ {
			dPred[o] = scaleLoss * (pred[t][o] - Y[t][o])
		}

		dWeights := make([]float64, E)
		for e := 0; e < E; e++ {
			if !mask[t][e] {
				continue
			}
			for o := 0; o < m.DOut; o++ {
				dWeights[e] += dPred[o] * expOut[t][e][o]
			}

			w := weights[t][e]
			dHidden := make([]float64, m.DHidden)
			for o := 0; o < m.DOut; o++ {
				dOutVal := dPred[o] * w
				m.GradB2[e][o] += dOutVal
				for h := 0; h < m.DHidden; h++ {
					m.GradW2[e][o][h] += dOutVal * hidden[t][e][h]
					dHidden[h] += dOutVal * m.W2[e][o][h]
				}
			}
			for h := 0; h < m.DHidden; h++ {
				ht := hidden[t][e][h]
				dPre := dHidden[h] * (1.0 - ht*ht)
				m.GradB1[e][h] += dPre
				for i := 0; i < m.DIn; i++ {
					m.GradW1[e][h][i] += dPre * X[t][i]
				}
			}
		}

		sumTop := 0.0
		dotWDW := 0.0
		for e := 0; e < E; e++ {
			if mask[t][e] {
				sumTop += P[t][e]
				dotWDW += weights[t][e] * dWeights[e]
			}
		}
		dP := make([]float64, E)
		for e := 0; e < E; e++ {
			if mask[t][e] {
				dP[e] = (dWeights[e] - dotWDW) / math.Max(sumTop, 1e-15)
			}
			if m.Mode == ModeSoftmaxAux {
				dP[e] += 0.05 * float64(E) * expertAvgP[e] / float64(T)
			}
		}

		dotPDP := 0.0
		for e := 0; e < E; e++ {
			dotPDP += P[t][e] * dP[e]
		}
		for e := 0; e < E; e++ {
			var dLogit float64
			if m.Mode == ModeKirchhoff {
				dLogG := P[t][e] * (dP[e] - dotPDP)
				dCost := -dLogG / costs[t][e]
				dLogit = dCost * (-sigmoid(-logits[t][e]))
			} else {
				dLogit = P[t][e] * (dP[e] - dotPDP)
			}
			for i := 0; i < m.DIn; i++ {
				m.GradWGate[e][i] += dLogit * X[t][i]
			}
		}
	}

	return mseLoss, P, dropPct
}

func StepBatchCE(m *MoELayer, X [][]float64, labels []int, lr float64, train bool) (float64, float64, [][]float64, float64) {
	T := len(X)
	E := m.NumExperts
	numClasses := m.DOut

	logits := make([][]float64, T)
	for t := 0; t < T; t++ {
		logits[t] = make([]float64, E)
		for e := 0; e < E; e++ {
			dot := 0.0
			for i := 0; i < m.DIn; i++ {
				dot += X[t][i] * m.WGate[e][i]
			}
			logits[t][e] = dot
		}
	}

	P, costs := m.ComputeRouting(logits)

	mask := make([][]bool, T)
	weights := make([][]float64, T)
	for t := 0; t < T; t++ {
		mask[t] = make([]bool, E)
		weights[t] = make([]float64, E)
		for k := 0; k < m.TopK; k++ {
			bestE := -1
			bestVal := -1.0
			for e := 0; e < E; e++ {
				if !mask[t][e] && P[t][e] > bestVal {
					bestVal = P[t][e]
					bestE = e
				}
			}
			if bestE != -1 {
				mask[t][bestE] = true
			}
		}
		sumTop := 0.0
		for e := 0; e < E; e++ {
			if mask[t][e] {
				sumTop += P[t][e]
			}
		}
		for e := 0; e < E; e++ {
			if mask[t][e] {
				weights[t][e] = P[t][e] / math.Max(sumTop, 1e-15)
			}
		}
	}

	capacity := 1.25 * (float64(T) * float64(m.TopK) / float64(E))
	usedCap := make([]float64, E)
	dropped := 0.0
	for t := 0; t < T; t++ {
		for e := 0; e < E; e++ {
			if mask[t][e] {
				if usedCap[e]+1.0 > capacity {
					weights[t][e] = 0.0
					mask[t][e] = false
					dropped += 1.0
				} else {
					usedCap[e] += 1.0
				}
			}
		}
	}
	dropPct := 100.0 * dropped / float64(T*m.TopK)

	hidden := make([][][]float64, T)
	expOut := make([][][]float64, T)
	probs := make([][]float64, T)
	ceLoss := 0.0
	correct := 0

	for t := 0; t < T; t++ {
		hidden[t] = make([][]float64, E)
		expOut[t] = make([][]float64, E)
		classLogits := make([]float64, numClasses)

		for e := 0; e < E; e++ {
			if !mask[t][e] {
				continue
			}
			hidden[t][e] = make([]float64, m.DHidden)
			expOut[t][e] = make([]float64, numClasses)
			for h := 0; h < m.DHidden; h++ {
				s := m.B1[e][h]
				for i := 0; i < m.DIn; i++ {
					s += m.W1[e][h][i] * X[t][i]
				}
				hidden[t][e][h] = math.Tanh(s)
			}
			for o := 0; o < numClasses; o++ {
				s := m.B2[e][o]
				for h := 0; h < m.DHidden; h++ {
					s += m.W2[e][o][h] * hidden[t][e][h]
				}
				expOut[t][e][o] = s
				classLogits[o] += weights[t][e] * s
			}
		}

		maxCL := classLogits[0]
		bestClass := 0
		for o := 1; o < numClasses; o++ {
			if classLogits[o] > maxCL {
				maxCL = classLogits[o]
				bestClass = o
			}
		}
		if bestClass == labels[t] {
			correct++
		}
		probs[t] = make([]float64, numClasses)
		sumExp := 0.0
		for o := 0; o < numClasses; o++ {
			probs[t][o] = math.Exp(classLogits[o] - maxCL)
			sumExp += probs[t][o]
		}
		for o := 0; o < numClasses; o++ {
			probs[t][o] /= sumExp
		}
		ceLoss -= math.Log(math.Max(probs[t][labels[t]], 1e-15))
	}

	ceLoss /= float64(T)
	acc := 100.0 * float64(correct) / float64(T)

	if !train {
		return ceLoss, acc, P, dropPct
	}

	for e := 0; e < E; e++ {
		for i := 0; i < m.DIn; i++ {
			m.GradWGate[e][i] = 0.0
		}
		for h := 0; h < m.DHidden; h++ {
			m.GradB1[e][h] = 0.0
			for i := 0; i < m.DIn; i++ {
				m.GradW1[e][h][i] = 0.0
			}
		}
		for o := 0; o < numClasses; o++ {
			m.GradB2[e][o] = 0.0
			for h := 0; h < m.DHidden; h++ {
				m.GradW2[e][o][h] = 0.0
			}
		}
	}

	expertAvgP := make([]float64, E)
	if m.Mode == ModeSoftmaxAux {
		for t := 0; t < T; t++ {
			for e := 0; e < E; e++ {
				expertAvgP[e] += P[t][e] / float64(T)
			}
		}
	}

	invT := 1.0 / float64(T)
	for t := 0; t < T; t++ {
		dLogitsOut := make([]float64, numClasses)
		for o := 0; o < numClasses; o++ {
			target := 0.0
			if o == labels[t] {
				target = 1.0
			}
			dLogitsOut[o] = (probs[t][o] - target) * invT
		}

		dWeights := make([]float64, E)
		for e := 0; e < E; e++ {
			if !mask[t][e] {
				continue
			}
			for o := 0; o < numClasses; o++ {
				dWeights[e] += dLogitsOut[o] * expOut[t][e][o]
			}

			w := weights[t][e]
			dHidden := make([]float64, m.DHidden)
			for o := 0; o < numClasses; o++ {
				dOutVal := dLogitsOut[o] * w
				m.GradB2[e][o] += dOutVal
				for h := 0; h < m.DHidden; h++ {
					m.GradW2[e][o][h] += dOutVal * hidden[t][e][h]
					dHidden[h] += dOutVal * m.W2[e][o][h]
				}
			}
			for h := 0; h < m.DHidden; h++ {
				ht := hidden[t][e][h]
				dPre := dHidden[h] * (1.0 - ht*ht)
				m.GradB1[e][h] += dPre
				for i := 0; i < m.DIn; i++ {
					m.GradW1[e][h][i] += dPre * X[t][i]
				}
			}
		}

		sumTop := 0.0
		dotWDW := 0.0
		for e := 0; e < E; e++ {
			if mask[t][e] {
				sumTop += P[t][e]
				dotWDW += weights[t][e] * dWeights[e]
			}
		}
		dP := make([]float64, E)
		for e := 0; e < E; e++ {
			if mask[t][e] {
				dP[e] = (dWeights[e] - dotWDW) / math.Max(sumTop, 1e-15)
			}
			if m.Mode == ModeSoftmaxAux {
				dP[e] += 0.05 * float64(E) * expertAvgP[e] * invT
			}
		}

		dotPDP := 0.0
		for e := 0; e < E; e++ {
			dotPDP += P[t][e] * dP[e]
		}
		for e := 0; e < E; e++ {
			var dLogit float64
			if m.Mode == ModeKirchhoff {
				dLogG := P[t][e] * (dP[e] - dotPDP)
				dCost := -dLogG / costs[t][e]
				dLogit = dCost * (-sigmoid(-logits[t][e]))
			} else {
				dLogit = P[t][e] * (dP[e] - dotPDP)
			}
			for i := 0; i < m.DIn; i++ {
				m.GradWGate[e][i] += dLogit * X[t][i]
			}
		}
	}

	m.StepSGD(lr)
	return ceLoss, acc, P, dropPct
}
func (m *MoELayer) StepSGD(lr float64) {
	for e := 0; e < m.NumExperts; e++ {
		for i := 0; i < m.DIn; i++ {
			m.WGate[e][i] -= lr * m.GradWGate[e][i]
		}
		for h := 0; h < m.DHidden; h++ {
			m.B1[e][h] -= lr * m.GradB1[e][h]
			for i := 0; i < m.DIn; i++ {
				m.W1[e][h][i] -= lr * m.GradW1[e][h][i]
			}
		}
		for o := 0; o < m.DOut; o++ {
			m.B2[e][o] -= lr * m.GradB2[e][o]
			for h := 0; h < m.DHidden; h++ {
				m.W2[e][o][h] -= lr * m.GradW2[e][o][h]
			}
		}
	}
}

func rawSinkhornUnderflow(logits [][]float64, eps float64) bool {
	T := len(logits)
	E := len(logits[0])
	for t := 0; t < T; t++ {
		rowSum := 0.0
		for e := 0; e < E; e++ {
			val := math.Exp(logits[t][e] / eps)
			if math.IsInf(val, 0) || math.IsNaN(val) {
				return true
			}
			rowSum += val
		}
		if rowSum == 0.0 || math.IsNaN(rowSum) {
			return true
		}
	}
	return false
}

func computeLoadMetrics(P [][]float64) (float64, float64, float64, int) {
	T := len(P)
	E := len(P[0])
	ideal := float64(T) / float64(E)
	loads := make([]float64, E)
	for t := 0; t < T; t++ {
		for e := 0; e < E; e++ {
			loads[e] += P[t][e]
		}
	}
	minLoad, maxLoad := math.Inf(1), 0.0
	var mean, sqSum float64
	aliveCount := 0
	for e := 0; e < E; e++ {
		rel := loads[e] / ideal
		if rel < minLoad {
			minLoad = rel
		}
		if rel > maxLoad {
			maxLoad = rel
		}
		if rel > 0.25 {
			aliveCount++
		}
		mean += rel
		sqSum += rel * rel
	}
	mean /= float64(E)
	variance := math.Max(0.0, sqSum/float64(E)-mean*mean)
	cv := math.Sqrt(variance) / mean
	return minLoad, maxLoad, cv, aliveCount
}

func generateMultiRegimeData(nSamples, dIn, dOut int, rng *rand.Rand) ([][]float64, [][]float64) {
	X := make([][]float64, nSamples)
	Y := make([][]float64, nSamples)
	probs := []float64{0.45, 0.20, 0.10, 0.08, 0.06, 0.05, 0.04, 0.02}
	for t := 0; t < nSamples; t++ {
		u := rng.Float64()
		cum := 0.0
		regime := 0
		for r, p := range probs {
			cum += p
			if u <= cum {
				regime = r
				break
			}
		}
		X[t] = make([]float64, dIn)
		Y[t] = make([]float64, dOut)
		phase := float64(regime+1) * 0.85
		for i := 0; i < dIn; i++ {
			X[t][i] = math.Sin(phase*float64(i+1)) + 0.35*rng.NormFloat64()
		}
		for o := 0; o < dOut; o++ {
			s := 0.0
			for i := 0; i < dIn; i++ {
				s += math.Cos(phase*float64(o+1)+X[t][i]) * X[t][(i+regime)%dIn]
			}
			Y[t][o] = math.Tanh(s / float64(dIn) * 3.0)
		}
	}
	return X, Y
}

const fmnistBaseURL = "http://fashion-mnist.s3-website.eu-central-1.amazonaws.com/"

func ensureFile(dir, filename string) (string, error) {
	path := filepath.Join(dir, filename)
	if _, err := os.Stat(path); err == nil {
		return path, nil
	}
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return "", err
	}
	fmt.Printf("Downloading %s...\n", filename)
	resp, err := http.Get(fmnistBaseURL + filename)
	if err != nil {
		return "", err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return "", fmt.Errorf("HTTP %d downloading %s", resp.StatusCode, filename)
	}
	out, err := os.Create(path)
	if err != nil {
		return "", err
	}
	defer out.Close()
	_, err = io.Copy(out, resp.Body)
	return path, err
}

func loadFashionMNIST(dir, imgFile, lblFile string, maxSamples int) ([][]float64, []int, error) {
	imgPath, err := ensureFile(dir, imgFile)
	if err != nil {
		return nil, nil, err
	}
	lblPath, err := ensureFile(dir, lblFile)
	if err != nil {
		return nil, nil, err
	}

	fImg, err := os.Open(imgPath)
	if err != nil {
		return nil, nil, err
	}
	defer fImg.Close()
	gzImg, err := gzip.NewReader(fImg)
	if err != nil {
		return nil, nil, err
	}
	defer gzImg.Close()

	var magicImg, numImg, rows, cols int32
	_ = binary.Read(gzImg, binary.BigEndian, &magicImg)
	_ = binary.Read(gzImg, binary.BigEndian, &numImg)
	_ = binary.Read(gzImg, binary.BigEndian, &rows)
	_ = binary.Read(gzImg, binary.BigEndian, &cols)

	fLbl, err := os.Open(lblPath)
	if err != nil {
		return nil, nil, err
	}
	defer fLbl.Close()
	gzLbl, err := gzip.NewReader(fLbl)
	if err != nil {
		return nil, nil, err
	}
	defer gzLbl.Close()

	var magicLbl, numLbl int32
	_ = binary.Read(gzLbl, binary.BigEndian, &magicLbl)
	_ = binary.Read(gzLbl, binary.BigEndian, &numLbl)

	n := int(numImg)
	if maxSamples > 0 && maxSamples < n {
		n = maxSamples
	}

	X := make([][]float64, n)
	Y := make([]int, n)
	raw := make([]byte, int(rows*cols))
	lblBuf := make([]byte, 1)

	for s := 0; s < n; s++ {
		_, _ = io.ReadFull(gzImg, raw)
		_, _ = io.ReadFull(gzLbl, lblBuf)
		Y[s] = int(lblBuf[0])

		// 2x2 average pooling: 28x28 -> 14x14 = 196 features, normalized to [-1, 1]
		feat := make([]float64, 196)
		idx := 0
		for r := 0; r < 28; r += 2 {
			for c := 0; c < 28; c += 2 {
				sum := float64(raw[r*28+c]) + float64(raw[r*28+c+1]) +
					float64(raw[(r+1)*28+c]) + float64(raw[(r+1)*28+c+1])
				feat[idx] = (sum/(4.0*255.0))*2.0 - 1.0
				idx++
			}
		}
		X[s] = feat
	}
	return X, Y, nil
}
func runFashionMNIST() {
	fmt.Println("\n[EXPERIMENT 5] Real-World Fashion-MNIST Vision-MoE Benchmark (16 Experts, Top-2, CF = 1.25)")
	fmt.Println("---------------------------------------------------------------------------------------------------")

	XTrain, YTrain, err := loadFashionMNIST("data", "train-images-idx3-ubyte.gz", "train-labels-idx1-ubyte.gz", 12000)
	if err != nil {
		fmt.Printf("Failed to load Fashion-MNIST train set: %v\n", err)
		return
	}
	XTest, YTest, err := loadFashionMNIST("data", "t10k-images-idx3-ubyte.gz", "t10k-labels-idx1-ubyte.gz", 2000)
	if err != nil {
		fmt.Printf("Failed to load Fashion-MNIST test set: %v\n", err)
		return
	}

	fmt.Printf("Loaded Fashion-MNIST (14x14 pooled): %d train images, %d test images, 10 classes.\n", len(XTrain), len(XTest))
	fmt.Println("---------------------------------------------------------------------------------------------------")
	fmt.Printf("%-28s | %-10s | %-10s | %-10s | %-11s | %-12s\n",
		"Vision-MoE Architecture", "Test Acc %", "Test Loss", "Dropped %", "Active Exp.", "Final MaxLoad")
	fmt.Println("---------------------------------------------------------------------------------------------------")

	configs := []struct {
		name string
		mode RouterMode
		iter int
		lr   float64
	}{
		{"Standard Softmax MoE", ModeSoftmax, 1, 0.12},
		{"Softmax + Aux-Loss (Switch)", ModeSoftmaxAux, 1, 0.12},
		{"Sinkhorn-MoE (eps=0.08)", ModeSinkhorn, 8, 0.12},
		{"Kirchhoff-MoE (Ours, 8 it)", ModeKirchhoff, 8, 0.12},
	}

	batchSize := 256
	epochs := 6

	for _, cfg := range configs {
		rng := rand.New(rand.NewSource(2026))
		model := NewMoELayer(196, 32, 10, 16, 2, cfg.iter, cfg.mode, rng)
		for i := 0; i < 196; i++ {
			model.WGate[0][i] += 0.15
		}

		for ep := 0; ep < epochs; ep++ {
			perm := rng.Perm(len(XTrain))
			for start := 0; start+batchSize <= len(XTrain); start += batchSize {
				bx := make([][]float64, batchSize)
				by := make([]int, batchSize)
				for b := 0; b < batchSize; b++ {
					idx := perm[start+b]
					bx[b] = XTrain[idx]
					by[b] = YTrain[idx]
				}
				StepBatchCE(model, bx, by, cfg.lr, true)
			}
		}

		testLoss, testAcc, pTest, dropPct := StepBatchCE(model, XTest, YTest, 0.0, false)
		_, maxL, _, alive := computeLoadMetrics(pTest)

		fmt.Printf("%-28s | %9.2f%% | %10.4f | %9.1f%% | %8d/16 | %11.2fx\n",
			cfg.name, testAcc, testLoss, dropPct, alive, maxL)
	}
	fmt.Println("===================================================================================================")
}

func main() {
	fastOnly := flag.Bool("fast", false, "Run only Experiments 1-4 (skip Fashion-MNIST download/training)")
	flag.Parse()

	fmt.Println("===================================================================================================")
	fmt.Println("  MULTIPLICATIVE KIRCHHOFF-BECKMANN MoE ROUTING BENCHMARK (PURE GO, ZERO-DEPENDENCY)")
	fmt.Println("===================================================================================================")

	// Experiment 1: Load balancing under artificial gate collapse
	rng1 := rand.New(rand.NewSource(42))
	T1, dIn1, E1 := 2048, 64, 16
	X1 := make([][]float64, T1)
	for t := 0; t < T1; t++ {
		X1[t] = make([]float64, dIn1)
		for i := 0; i < dIn1; i++ {
			X1[t][i] = rng1.NormFloat64()
		}
	}

	baseRouter := NewMoELayer(dIn1, 32, 4, E1, 2, 10, ModeKirchhoff, rng1)
	for i := 0; i < dIn1; i++ {
		baseRouter.WGate[0][i] += 0.65
	}
	logits1 := make([][]float64, T1)
	for t := 0; t < T1; t++ {
		logits1[t] = make([]float64, E1)
		for e := 0; e < E1; e++ {
			for i := 0; i < dIn1; i++ {
				logits1[t][e] += X1[t][i] * baseRouter.WGate[e][i]
			}
		}
	}

	fmt.Println("\n[EXPERIMENT 1] Load Balancing Under Gate Collapse (T=2048, E=16, Ideal Load = 1.00x, CV = 0.00)")
	fmt.Println("---------------------------------------------------------------------------------------------------")
	fmt.Printf("%-30s | %-10s | %-10s | %-10s | %-12s | %-10s\n",
		"Routing Mechanism", "Max Load", "Min Load", "Load CV", "Alive Exp.", "Time")
	fmt.Println("---------------------------------------------------------------------------------------------------")

	modes1 := []struct {
		name string
		mode RouterMode
		iter int
	}{
		{"Standard Softmax", ModeSoftmax, 1},
		{"Sinkhorn (eps=0.08, 10 it)", ModeSinkhorn, 10},
		{"Kirchhoff (Ours, 4 it)", ModeKirchhoff, 4},
		{"Kirchhoff (Ours, 10 it)", ModeKirchhoff, 10},
	}

	for _, tc := range modes1 {
		baseRouter.Mode = tc.mode
		baseRouter.NIters = tc.iter
		t0 := time.Now()
		P, _ := baseRouter.ComputeRouting(logits1)
		dt := time.Since(t0)
		minL, maxL, cv, alive := computeLoadMetrics(P)
		fmt.Printf("%-30s | %9.2fx | %9.4fx | %10.4f | %9d/%-2d | %10v\n",
			tc.name, maxL, minL, cv, alive, E1, dt.Round(time.Microsecond))
	}
	fmt.Printf("%-30s | Raw IEEE-754 Underflow/Overflow at eps=0.001? -> %v\n",
		"Sinkhorn Numerical Stability", rawSinkhornUnderflow(logits1, 0.001))

	// Experiment 2: Batch-size scale invariance across T = 16 .. 4096
	fmt.Println("\n[EXPERIMENT 2] Batch-Size Scale Invariance (T = 16 .. 4096, Zero Hyperparameter Tuning)")
	fmt.Println("---------------------------------------------------------------------------------------------------")
	fmt.Printf("%-12s | %-28s | %-28s\n", "Batch Size T", "Kirchhoff Max/Min Load (CV)", "Sinkhorn Max/Min Load (CV)")
	fmt.Println("---------------------------------------------------------------------------------------------------")
	for _, batchT := range []int{16, 128, 1024, 4096} {
		rngB := rand.New(rand.NewSource(100 + int64(batchT)))
		logB := make([][]float64, batchT)
		for t := 0; t < batchT; t++ {
			logB[t] = make([]float64, E1)
			for e := 0; e < E1; e++ {
				logB[t][e] = rngB.NormFloat64()
			}
			logB[t][0] += 2.5
		}
		baseRouter.Mode = ModeKirchhoff
		baseRouter.NIters = 10
		pK, _ := baseRouter.ComputeRouting(logB)
		minK, maxK, cvK, _ := computeLoadMetrics(pK)

		baseRouter.Mode = ModeSinkhorn
		baseRouter.NIters = 10
		pS, _ := baseRouter.ComputeRouting(logB)
		minS, maxS, cvS, _ := computeLoadMetrics(pS)

		fmt.Printf("%-12d | %5.2fx / %6.4fx (CV=%.3f) | %5.2fx / %6.4fx (CV=%.3f)\n",
			batchT, maxK, minK, cvK, maxS, minS, cvS)
	}
	// Experiment 3: End-to-end MoE neural network training (500 steps, Capacity Factor = 1.25)
	fmt.Println("\n[EXPERIMENT 3] End-to-End MoE Training (500 steps, Capacity Factor = 1.25, 16 Experts, Top-2)")
	fmt.Println("---------------------------------------------------------------------------------------------------")
	fmt.Printf("%-28s | %-10s | %-10s | %-10s | %-11s | %-12s\n",
		"MoE Training Architecture", "Train MSE", "Test MSE", "Dropped %", "Active Exp.", "Final MaxLoad")
	fmt.Println("---------------------------------------------------------------------------------------------------")

	rngData := rand.New(rand.NewSource(777))
	XTrain, YTrain := generateMultiRegimeData(512, 16, 4, rngData)
	XTest, YTest := generateMultiRegimeData(256, 16, 4, rngData)

	trainConfigs := []struct {
		name string
		mode RouterMode
		iter int
		lr   float64
	}{
		{"Standard Softmax MoE", ModeSoftmax, 1, 0.08},
		{"Softmax + Aux-Loss (Switch)", ModeSoftmaxAux, 1, 0.08},
		{"Sinkhorn-MoE (eps=0.08)", ModeSinkhorn, 8, 0.08},
		{"Kirchhoff-MoE (Ours, 8 it)", ModeKirchhoff, 8, 0.08},
	}

	for _, cfg := range trainConfigs {
		rngModel := rand.New(rand.NewSource(2026))
		model := NewMoELayer(16, 24, 4, 16, 2, cfg.iter, cfg.mode, rngModel)
		for i := 0; i < 16; i++ {
			model.WGate[0][i] += 0.4
		}

		var trainMSE float64
		for step := 0; step < 500; step++ {
			trainMSE, _, _ = model.ForwardAndBackward(XTrain, YTrain, true)
			model.StepSGD(cfg.lr)
		}
		testMSE, pTest, dropPct := model.ForwardAndBackward(XTest, YTest, false)
		_, maxL, _, alive := computeLoadMetrics(pTest)

		fmt.Printf("%-28s | %10.5f | %10.5f | %9.1f%% | %8d/16 | %11.2fx\n",
			cfg.name, trainMSE, testMSE, dropPct, alive, maxL)
	}
	fmt.Println("===================================================================================================")

	// Experiment 4: Topology-Aware Multi-Node GPU Routing (4 Nodes x 4 GPUs, NVLink vs. InfiniBand)
	fmt.Println("\n[EXPERIMENT 4] Topology-Aware Multi-Node GPU Cluster Routing (4 Nodes x 4 Experts, T=2048)")
	fmt.Println("---------------------------------------------------------------------------------------------------")
	fmt.Printf("%-30s | %-12s | %-12s | %-16s | %-12s\n",
		"Routing Mechanism", "Max Load", "Load CV", "Cross-Node Traffic", "Avg Comm Cost")
	fmt.Println("---------------------------------------------------------------------------------------------------")

	topoMatrix := make([][]float64, T1)
	for t := 0; t < T1; t++ {
		tokenNode := t % 4
		topoMatrix[t] = make([]float64, E1)
		for e := 0; e < E1; e++ {
			expertNode := e / 4
			if tokenNode == expertNode {
				topoMatrix[t][e] = 0.05
			} else {
				topoMatrix[t][e] = 0.85
			}
		}
	}

	baseRouter.Mode = ModeSoftmax
	pSoftTopo, _ := baseRouter.ComputeRouting(logits1)

	baseRouter.Mode = ModeSinkhorn
	baseRouter.NIters = 10
	pSinkTopo, _ := baseRouter.ComputeRouting(logits1)

	pKirchTopo := make([][]float64, T1)
	costsTopo := make([][]float64, T1)
	for t := 0; t < T1; t++ {
		pKirchTopo[t] = make([]float64, E1)
		costsTopo[t] = make([]float64, E1)
		for e := 0; e < E1; e++ {
			costsTopo[t][e] = softplus(-logits1[t][e]) + topoMatrix[t][e]
		}
	}
	lamTopo := make([]float64, E1)
	for e := 0; e < E1; e++ {
		lamTopo[e] = 1.0
	}
	for iter := 0; iter < 10; iter++ {
		load := make([]float64, E1)
		for t := 0; t < T1; t++ {
			sumG := 0.0
			for e := 0; e < E1; e++ {
				g := 1.0 / (lamTopo[e] * costsTopo[t][e])
				pKirchTopo[t][e] = g
				sumG += g
			}
			invSum := 1.0 / sumG
			for e := 0; e < E1; e++ {
				pKirchTopo[t][e] *= invSum
				load[e] += pKirchTopo[t][e]
			}
		}
		for e := 0; e < E1; e++ {
			rel := math.Max(1e-4, load[e]/(float64(T1)/float64(E1)))
			lamTopo[e] *= math.Pow(rel, 0.75)
		}
	}

	topoResults := []struct {
		name string
		P    [][]float64
	}{
		{"Softmax (Topology-Blind)", pSoftTopo},
		{"Sinkhorn (Topology-Blind)", pSinkTopo},
		{"Kirchhoff (Topology-Aware)", pKirchTopo},
	}

	for _, res := range topoResults {
		_, maxL, cv, _ := computeLoadMetrics(res.P)
		crossNode := 0.0
		commCost := 0.0
		for t := 0; t < T1; t++ {
			tokenNode := t % 4
			for e := 0; e < E1; e++ {
				expertNode := e / 4
				if tokenNode != expertNode {
					crossNode += res.P[t][e]
				}
				commCost += res.P[t][e] * topoMatrix[t][e]
			}
		}
		fmt.Printf("%-30s | %11.2fx | %12.4f | %15.1f%% | %13.4f\n",
			res.name, maxL, cv, 100.0*crossNode/float64(T1), commCost/float64(T1))
	}
	fmt.Println("===================================================================================================")

	if !*fastOnly {
		runFashionMNIST()
	}
}
