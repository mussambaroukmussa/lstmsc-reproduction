// Builds the IEEE-style term paper (.docx) from results/summary.json and figures/.
const fs = require('fs'), path = require('path');
const D = require('docx');
const { Document, Packer, Paragraph, TextRun, ImageRun, Table, TableRow, TableCell, AlignmentType, WidthType,
  BorderStyle, SectionType, TabStopType, ShadingType, VerticalAlign, LineRuleType, Footer, PageNumber, ExternalHyperlink } = D;

const ROOT = path.join(__dirname, '..');
const S = JSON.parse(fs.readFileSync(process.env.SUMMARY || path.join(ROOT, 'results', 'summary.json')));
const FIG = n => path.join(ROOT, 'figures', n);
const TNR = 'Times New Roman';

// ---------- number helpers ----------
const f2 = x => x.toFixed(2), f1 = x => x.toFixed(1), f3 = x => x.toFixed(3);
const has = c => S[c] !== undefined;
const ms = (c, k = 'MAPE', d = 2) => S[c].n > 1 ? `${S[c][k + '_mean'].toFixed(d)} ± ${S[c][k + '_std'].toFixed(d)}` : `${S[c][k + '_mean'].toFixed(d)}`;
const mean = (c, k = 'MAPE') => S[c][k + '_mean'];
const E = 'AEP24_E_paper_noSC', B = 'AEP24_B_paper', A = 'AEP24_A_load', C = 'AEP24_C_temp', C2 = 'AEP24_C2_tempahead', Dn = 'AEP24_D_temp_noSC';
const pct = (a, b) => ((a - b) / a * 100);   // relative reduction from a to b
const BL = S.baselines;

// ---------- text helpers ----------
// inline markup: *italic*, **bold**, ^sup^, ~sub~
function runs(text, base = {}) {
  text = text.replace(/(^|[\s\[(,])-(?=\d)/g, '$1−');
  const out = []; const re = /(\*\*[^*]+\*\*|\*[^*]+\*|\^[^^]+\^|~[^~]+~)/g; let last = 0, m;
  while ((m = re.exec(text))) {
    if (m.index > last) out.push(new TextRun({ text: text.slice(last, m.index), font: TNR, ...base }));
    const t = m[0];
    if (t.startsWith('**')) out.push(new TextRun({ font: TNR, ...base, text: t.slice(2, -2), bold: true }));
    else if (t.startsWith('*')) out.push(new TextRun({ font: TNR, ...base, text: t.slice(1, -1), italics: true }));
    else if (t.startsWith('^')) out.push(new TextRun({ font: TNR, ...base, text: t.slice(1, -1), superScript: true }));
    else out.push(new TextRun({ font: TNR, ...base, text: t.slice(1, -1), subScript: true }));
    last = m.index + t.length;
  }
  if (last < text.length) out.push(new TextRun({ text: text.slice(last), font: TNR, ...base }));
  return out;
}
const P = (text, o = {}) => new Paragraph({ children: runs(text, { size: o.size || 20 }), alignment: o.align || AlignmentType.JUSTIFIED,
  indent: o.noIndent ? undefined : { firstLine: 202 }, spacing: { after: o.after ?? 0, before: o.before ?? 0, line: 230, lineRule: LineRuleType.AUTO }, keepNext: o.keepNext });
const roman = ['I', 'II', 'III', 'IV', 'V', 'VI', 'VII', 'VIII', 'IX', 'X'];
let secN = 0, subN = 0;
const H1 = t => { subN = 0; return new Paragraph({ children: [new TextRun({ text: `${roman[secN++]}. ${t}`, font: TNR, size: 20, smallCaps: true })],
  alignment: AlignmentType.CENTER, spacing: { before: 200, after: 100 }, keepNext: true }); };
const H2 = t => new Paragraph({ children: [new TextRun({ text: `${String.fromCharCode(65 + subN++)}. ${t}`, font: TNR, size: 20, italics: true })],
  spacing: { before: 120, after: 60 }, keepNext: true });
const BUL = t => new Paragraph({ children: runs(t, { size: 20 }), alignment: AlignmentType.JUSTIFIED, numbering: { reference: 'bul', level: 0 }, spacing: { after: 20, line: 230 } });
let eqN = 0;
const EQ = t => new Paragraph({ children: [...runs(t, { size: 20, italics: false }), new TextRun({ text: `\t(${++eqN})`, font: TNR, size: 20 })],
  tabStops: [{ type: TabStopType.CENTER, position: 2520 }, { type: TabStopType.RIGHT, position: 5040 }], spacing: { before: 60, after: 60 }, indent: { left: 0 },
  alignment: AlignmentType.LEFT, keepNext: false });
const EQL = t => EQ('\t' + t);
let figN = 0;
function FIGURE(file, caption, widthIn = 3.45) {
  const buf = fs.readFileSync(FIG(file)); const { w, h } = pngSize(buf);
  const wpx = widthIn * 96, hpx = wpx * h / w;
  return [new Paragraph({ children: [new ImageRun({ data: buf, type: 'png', transformation: { width: wpx, height: hpx } })], alignment: AlignmentType.CENTER, spacing: { before: 100 }, keepNext: true }),
    new Paragraph({ children: runs(`Fig. ${++figN}.  ${caption}`, { size: 16 }), alignment: AlignmentType.JUSTIFIED, spacing: { after: 140, before: 40 } })];
}
function pngSize(b) { return { w: b.readUInt32BE(16), h: b.readUInt32BE(20) }; }
let tabN = 0;
const thin = { style: BorderStyle.SINGLE, size: 4, color: '000000' }, none = { style: BorderStyle.NONE, size: 0, color: 'FFFFFF' };
function TABLE(caption, head, rows, widths, opts = {}) {
  const total = widths.reduce((a, b) => a + b, 0);
  const cell = (t, i, isHead, rowIdx) => new TableCell({
    width: { size: widths[i], type: WidthType.DXA }, verticalAlign: VerticalAlign.CENTER,
    margins: { top: 25, bottom: 25, left: 50, right: 50 },
    shading: opts.highlight && opts.highlight.includes(rowIdx) ? { type: ShadingType.CLEAR, fill: 'EDEDED', color: 'auto' } : undefined,
    borders: { top: isHead ? thin : none, bottom: isHead || rowIdx === rows.length - 1 ? thin : none, left: none, right: none },
    children: [new Paragraph({ children: runs(String(t), { size: 15, bold: isHead }), alignment: i === 0 ? AlignmentType.LEFT : AlignmentType.CENTER })] });
  return [
    new Paragraph({ children: [new TextRun({ text: `TABLE ${roman[tabN++]}`, font: TNR, size: 16 })], alignment: AlignmentType.CENTER, spacing: { before: 140 }, keepNext: true }),
    new Paragraph({ children: [new TextRun({ text: caption, font: TNR, size: 16, smallCaps: true })], alignment: AlignmentType.CENTER, spacing: { after: 60 }, keepNext: true }),
    new Table({ width: { size: total, type: WidthType.DXA }, columnWidths: widths, alignment: AlignmentType.CENTER,
      rows: [new TableRow({ tableHeader: true, cantSplit: true, children: head.map((t, i) => cell(t, i, true, -1)) }),
        ...rows.map((r, ri) => new TableRow({ cantSplit: true, children: r.map((t, i) => cell(t, i, false, ri)) }))] }),
    ...(opts.note ? [new Paragraph({ children: runs(opts.note, { size: 14 }), alignment: AlignmentType.JUSTIFIED, spacing: { before: 40, after: 120 } })] : [new Paragraph({ spacing: { after: 100 }, children: [] })])];
}

// ================= numbers used in the text =================
const rep = { RMSE: 731.30, MAE: 518.81, MAPE: 3.46 };
const bestB = S[B].per_seed.reduce((a, b) => a.MAPE < b.MAPE ? a : b);
const gapMean = mean(B) - rep.MAPE;
const pastHelps = pct(mean(B), mean(C)) > 5;
const redC = pct(mean(B), mean(C)), redC2 = pct(mean(B), mean(C2)), redA = pct(mean(B), mean(A));
const noise = S.noise_C2;
const N = k => noise[k] ? `${f2(noise[k].mean)}` : 'n/a';
const Nd = k => (S.noise_C2_daily || {})[k] ? f2(S.noise_C2_daily[k].mean) : 'n/a';
const Nd3 = k => (S.noise_C3_daily || {})[k] ? f2(S.noise_C3_daily[k].mean) : 'n/a';
const ens = c => S[c].ensemble;
const leadB = S[B].lead_mape, leadC2 = S[C2].lead_mape;
const isoT = has('ISONE24_temp'), isoN = has('ISONE24_notemp'), h1 = has('AEP1_B_paper');
const mB = S[B].month_mape, mC2 = S[C2].month_mape;
const monthName = ['', 'Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];
const monthGain = Object.keys(mB).map(k => [k, pct(mB[k], mC2[k])]).sort((a, b) => b[1] - a[1]);

// ================= content =================
const title = 'Reproducing and Improving LSTM-SC for 24-Hour-Ahead Electric Load Forecasting: A Multi-Seed Study with Weather Inputs on the AEP Dataset';
const PRD = S.paired || {}; const pr = k => PRD[k];
const abstract = `*Abstract*—Hybrid deep networks are often reported to beat earlier load forecasters by small margins, usually from a single training run. We reproduce the LSTM–split-convolution network (LSTM-SC) of Ullah *et al.* (PeerJ Computer Science, 2023) for 24-hour-ahead forecasting on the public American Electric Power (AEP) dataset, re-implementing it from scratch in PyTorch with the authors' exact data splits, inputs and two-stage training schedule, and training it with five random seeds. Our reproduction gives a test MAPE of ${ms(B)}% (RMSE ${ms(B, 'RMSE', 1)} MW) against the reported single-run 3.46%, which lies inside our seed range (${f2(S[B].MAPE_min)}–${f2(S[B].MAPE_max)}%). We also document differences between the paper's text and its released code. Because the AEP data contain no weather, we add hourly 2-m temperature from NASA POWER (MERRA-2) averaged over four cities in AEP's service area. Our main improvement uses only temperature observed up to the forecast time, so it needs no weather forecast: it lowers MAPE to ${ms(C)}%, a ${f1(redC)}% relative reduction that holds for every seed (paired difference ${f2(pr(C + '_vs_' + B).paired_mean)} ± ${f2(pr(C + '_vs_' + B).paired_std)} points). As an upper bound, a perfect next-day temperature forecast gives ${ms(C2)}%; trained with simulated forecast errors, the model keeps ${Nd3(2)}% under a day-long 2 °C error. On AEP and in this setup, removing the split-convolution modules did not reduce accuracy (${ms(E)}% vs. ${f2(mean(B))}%), which suggests that the inputs matter more than the hybrid architecture.`;
const indexTerms = '*Index Terms*—Short-term load forecasting, LSTM, convolutional neural networks, reproducibility, ablation study, temperature, NASA POWER.';

const body = [];
// ---- I. Introduction
body.push(H1('Introduction'));
body.push(P(`Short-term load forecasting (STLF), predicting electricity demand from one hour to a few days ahead, drives unit commitment, economic dispatch, reserve scheduling and demand response [1], [2]. Errors are expensive: an under-forecast forces costly peaking units or imports, while an over-forecast wastes committed generation. Load depends on daily and weekly routines, holidays and, strongly, on weather, which makes the relationship non-linear and non-stationary [2].`));
body.push(P(`Deep learning has become the main tool for STLF. Recurrent networks such as the long short-term memory (LSTM) [3] model temporal dependence [4], [5], and hybrids that combine convolutional and recurrent layers are reported to extract both local patterns and longer dependencies [6], [7]. Ullah *et al.* [8] proposed LSTM-SC, which places two LSTM layers *before* two Inception-style split-convolution (SC) modules [9], the reverse of the usual CNN–LSTM order, and reported state-of-the-art accuracy on a Pakistani national-grid dataset and on two public datasets, AEP and ISO New England (ISO-NE).`));
body.push(P(`Differences between such models are often a few tenths of a percentage point of MAPE, and they are usually reported from a single training run. Random initialisation and data shuffling alone can move results by a similar amount [10], [11], so a single number can overstate a model's advantage. This term project therefore asks two questions: (i) can the AEP result of LSTM-SC be reproduced independently, and how large is its run-to-run spread; and (ii) can it be improved by adding weather, which the AEP data lack even though [8] showed that temperature matters on ISO-NE?`));
body.push(P(`Our contributions are:`, { keepNext: true }));
body.push(BUL(`An independent PyTorch re-implementation of LSTM-SC that matches the authors' released Keras model layer by layer (240,064 trainable parameters, apart from 384 redundant LSTM biases that PyTorch adds), trained with five seeds on the authors' own AEP splits, with mean ± standard deviation reported.`));
body.push(BUL(`A documented list of differences between the paper's description and the released code, and an explanation of the gap between our numbers and the reported ones.`));
body.push(BUL(`An hourly temperature series for AEP's service area built from NASA POWER and aligned to the AEP timestamps. Using only temperature observed up to the forecast time, it lowers MAPE by ${f1(redC)}% for every seed, our main improvement.`));
body.push(BUL(`An ablation on the same test set (load only; load + calendar; + temperature; without SC modules) with paired per-seed differences and day-block bootstrap intervals, and an upper-bound experiment with next-day temperature.`));
body.push(BUL(`A robustness test of the weather-informed model under simulated temperature-forecast errors of 1–3 °C, and analysis of where the improvement occurs (lead time, season).`));

// ---- II. Related work
body.push(H1('Related Work'));
body.push(P(`Classical STLF used regression, time-series and shallow neural models; Hippert *et al.* [1] reviewed early neural forecasters and warned that many studies lacked fair comparisons with simple baselines. Hong and Fan [2] surveyed the field and stressed that temperature is the dominant external driver of load. With deep learning, Ryu *et al.* [12] used deep feed-forward networks for demand-side STLF, Marino *et al.* [13] applied sequence-to-sequence LSTMs to building load, and Kong *et al.* [4] showed that LSTMs forecast volatile residential load better than shallow models. Hewamalage *et al.* [5] reviewed recurrent networks for forecasting and noted their sensitivity to preprocessing and training choices.`));
body.push(P(`Hybrid models dominate recent work. Alhussein *et al.* [6] and Rafi *et al.* [7] combined CNN feature extraction with LSTM layers for household and system load, and [8] compares LSTM-SC with these and with M-BDLSTM, ResNet-LSTM, ANN-LSTM and another CNN/RNN hybrid. Interestingly, in the AEP 24-h comparison of [8], a plain LSTM (3.39% MAPE) and the hybrid of Hussain *et al.* (3.33%) are listed with lower MAPE than LSTM-SC (3.46%), although LSTM-SC is best on NTDC and ISO-NE. Small, single-run differences like these motivate a multi-seed reproduction.`));
body.push(P(`Reproducibility has become a research topic in itself. Bouthillier *et al.* [10] showed that conclusions drawn from single runs often do not survive re-running with other seeds, and the NeurIPS 2019 reproducibility programme [11] recommended reporting variance over several runs and releasing code and data. This project follows those recommendations.`));

// ---- III. Method of the original paper
body.push(H1('Method of the Original Paper'));
body.push(H2('Network architecture'));
body.push(P(`Fig. 1 shows LSTM-SC as released by the authors. The input is a window of *T* = 24 past hours with *F* features. Two LSTM layers of 48 units each return their full output sequence. For each time step *t*, an LSTM layer computes`, { keepNext: true }));
body.push(EQL('*i*~t~ = σ(*W*~i~*x*~t~ + *U*~i~*h*~t−1~ + *b*~i~),   *f*~t~ = σ(*W*~f~*x*~t~ + *U*~f~*h*~t−1~ + *b*~f~)'));
body.push(EQL('*o*~t~ = σ(*W*~o~*x*~t~ + *U*~o~*h*~t−1~ + *b*~o~),   *g*~t~ = tanh(*W*~g~*x*~t~ + *U*~g~*h*~t−1~ + *b*~g~)'));
body.push(EQL('*c*~t~ = *f*~t~ ⊙ *c*~t−1~ + *i*~t~ ⊙ *g*~t~,   *h*~t~ = *o*~t~ ⊙ tanh(*c*~t~)'));
body.push(P(`where σ is the logistic function and ⊙ the element-wise product [3]. The 24 × 48 sequence then passes through two split-convolution modules. Each module has three parallel paths, a 1 × 1 convolution, a 1 × 1 followed by a kernel-3 convolution, and a 1 × 1 followed by a kernel-5 convolution, whose outputs are concatenated along the channel axis, as in the Inception block [9]. Every convolution is followed by batch normalisation [14] and the SELU activation [15], with L2 weight decay of 5 × 10^−4^. With the channel widths in Fig. 1 the second module outputs 24 × 256 features, which are flattened, passed through tanh and dropout (0.2), and mapped by a dense sigmoid layer to the *H* = 24 forecast hours (or *H* = 1 for one-step forecasting):`, { }));
body.push(EQL('*Z* = SC~2~(SC~1~(LSTM~2~(LSTM~1~(*X*)))) ∈ ℝ^24×256^'));
body.push(EQL('ŷ = sigmoid(*W*~d~ · dropout(tanh(vec(*Z*))) + *b*~d~)'));
body.push(...FIGURE('fig1_architecture.png', 'LSTM-SC as implemented in the authors\' released code [16] and in our PyTorch re-implementation. Channel counts are for the AEP model (240,064 trainable parameters).'));
body.push(H2('Training procedure'));
body.push(P(`The model minimises the mean absolute error (MAE) of the min–max scaled load with Adam [17]. Stage 1 uses a learning rate of 10^−3^ and batches of 32; the checkpoint with the lowest validation loss is kept. Stage 2 reloads that checkpoint and fine-tunes with a learning rate of 10^−4^ and batches of 256, again keeping the best validation checkpoint. The released notebooks run each stage for 30 epochs.`));
body.push(H2('Differences between the paper and the released code'));
body.push(P(`While re-implementing the model we compared the paper's text [8] with the released notebooks [16]. Table I lists the differences. We follow the **code**, because it is the code that produced the reported AEP numbers.`));
body.push(...TABLE('Paper Text vs. Released Code', ['Item', 'Paper [8]', 'Code [16]'], [
  ['Skip connections', '3 (64-filter 1×1 blocks)', 'none'],
  ['SC module 2 widths', '64/48/64/16/64', '64/64/128/16/64'],
  ['Dropout rate', 'not stated', '0.2'],
  ['L2 coefficient', 'not stated', '5 × 10^−4^'],
  ['Epochs per stage', 'not stated', '30 (best checkpoint)'],
  ['Number of runs', 'single, no variance', 'single'],
], [1500, 1850, 1650]));
// ---- IV. Dataset and setup
body.push(H1('Dataset and Experimental Setup'));
body.push(H2('AEP load data and inputs'));
body.push(P(`The AEP dataset holds 121,296 hourly loads of American Electric Power's eastern zone in PJM from 1 Oct 2004 to 3 Aug 2018 (Fig. 2a) [18]. We use the authors' processed files [16] without change: a chronological 70/20/10 split into 84,907 training hours (to 8 Jun 2014), 24,259 validation hours (to 15 Mar 2017) and 12,130 test hours. The load is min–max scaled with the training minimum and maximum (9,669 and 25,695 MW); we verified that the scaling uses the training split only, so no test information leaks into training. The 21 inputs are the scaled load plus 20 calendar features: two holiday and two weekend indicators, and sine/cosine encodings of hour, day of week, month, day of year and four seasonal (winter, spring, summer, autumn) cycles.`));
body.push(P(`Sliding windows give *X*~i~ = rows *i*…*i*+23 and *y*~i~ = load at hours *i*+24…*i*+47, which yields 84,859 training, 24,211 validation and 12,082 test windows, exactly the counts in the authors' notebooks. The 1-hour task uses the same windows with *H* = 1.`));
body.push(...FIGURE('fig2_data.png', '(a) AEP daily mean load with the chronological train/validation/test split. (b) Hourly load against the four-city mean temperature from NASA POWER (random sample of 8,000 hours): the U-shape shows heating demand in winter and cooling demand in summer.'));
body.push(H2('Temperature data (our addition)'));
body.push(P(`AEP's service area spans several states, so we took hourly 2-m air temperature (T2M) from the NASA POWER project [19], which is derived from the MERRA-2 reanalysis [20], at four cities: Columbus (OH), Fort Wayne (IN), Charleston (WV) and Roanoke (VA). The series (1 Sep 2004 – 5 Aug 2018, 122,088 hours per city) had no missing values. The processed AEP file has exactly one row per hour on a continuous local (US Eastern) clock. We therefore converted the UTC weather series to US Eastern wall-clock time, averaged the two values of the repeated hour at each autumn clock change, interpolated the missing hour at each spring change, and then took the simple mean of the four cities; every one of the 121,296 load hours received a temperature value. Temperature is scaled with the training-period minimum and maximum. Load and temperature are related by a clear U-shape (Fig. 2b), which a linear correlation hides (*r* = −0.07) but which a non-linear model can use.`));
body.push(P(`Two temperature inputs are used. *Past temperature* is the mean temperature at the 24 input hours, up to and including the forecast origin; it is information an operator already has when issuing the forecast, so configuration C uses nothing from the target hours. *Next-day temperature* is the temperature at the 24 target hours, entered as an extra column aligned with the input window. In operation this is a day-ahead weather forecast, which system operators routinely use [2]; here we use the reanalysis value as a perfect forecast and then test robustness to forecast error by adding Gaussian noise to it at test time (Section VI).`));
body.push(H2('Implementation, metrics and baselines'));
body.push(P(`The model is written in PyTorch [21] and matches the Keras model layer by layer. The only parameter-count difference is that PyTorch's LSTM keeps two bias vectors per gate, which adds 384 parameters that are mathematically redundant. We copied Keras's defaults that affect training: Glorot-uniform input weights, orthogonal recurrent weights, forget-gate bias 1, batch-norm momentum 0.99 and ε = 10^−3^, and Adam ε = 10^−7^. The L2 penalty is added to the loss, as Keras does. Each stage runs for at most 30 epochs, as in the notebooks; to fit the compute budget (two CPU cores) we stop a stage early after 6 epochs without validation improvement. The main configurations are trained with seeds 1–5; because of the compute budget some secondary runs use fewer seeds (the number is given with every result). All runs are evaluated on the untouched test set with the checkpoint chosen on validation loss.`));
body.push(P(`Errors are computed on the de-scaled forecasts in MW over all test windows and all 24 lead hours:`, { keepNext: true }));
body.push(EQL('RMSE = √( (1/*N*) Σ (*y* − ŷ)² ),   MAE = (1/*N*) Σ |*y* − ŷ|'));
body.push(EQL('MAPE = (100/*N*) Σ |(*y* − ŷ)/*y*|  (%)'));
body.push(P(`For reference we also report three simple forecasters on the same windows: persistence (next 24 h = last 24 h), a weekly seasonal naive forecast (same hour one week earlier), and ridge regression on the same 24 × 21 inputs.`));
body.push(P(`**Statistical treatment.** A test window starts every hour, so consecutive windows share 23 of their 24 target hours and their errors are strongly correlated; treating the 12,082 windows (289,968 hourly errors) as independent samples would overstate the precision of any comparison. We therefore quantify uncertainty in two ways. First, configurations are compared *by seed*: runs with the same seed share initialisation and data order, so the per-seed difference in MAPE (the paired difference) isolates the effect of the change being tested. Second, for the difference between the seed-averaged forecasts of two configurations we compute a 95% interval with a block bootstrap that resamples whole forecast-origin days (blocks of 24 consecutive windows, 2,000 resamples), which respects the dependence between overlapping windows.`));

// ---- V. Reproduction
body.push(H1('Reproduction vs. Reported Results'));
const repRows = [
  ['Reported, LSTM-SC [8] (1 run)', '731.30', '518.81', '3.46'],
  ['Ours, mean ± std (5 seeds)', ms(B, 'RMSE', 1), ms(B, 'MAE', 1), ms(B)],
  [`Ours, best seed (seed ${bestB.seed})`, f1(bestB.RMSE), f1(bestB.MAE), f2(bestB.MAPE)],
  ['Ours, 5-seed ensemble', f1(ens(B).RMSE), f1(ens(B).MAE), f2(ens(B).MAPE)],
  ['Persistence (last 24 h)', f1(BL['Persistence (last 24 h)'].RMSE), f1(BL['Persistence (last 24 h)'].MAE), f2(BL['Persistence (last 24 h)'].MAPE)],
  ['Seasonal naive (1 week)', f1(BL['Seasonal naive (same hour last week)'].RMSE), f1(BL['Seasonal naive (same hour last week)'].MAE), f2(BL['Seasonal naive (same hour last week)'].MAPE)],
  ['Ridge regression', f1(BL['Ridge regression (same inputs)'].RMSE), f1(BL['Ridge regression (same inputs)'].MAE), f2(BL['Ridge regression (same inputs)'].MAPE)],
];
if (h1) repRows.push(['1-h ahead: reported [8]', '130.08', '97.78', '0.67'], [`1-h ahead: ours (${S['AEP1_B_paper'].n} seed${S['AEP1_B_paper'].n > 1 ? 's' : ''})`, ms('AEP1_B_paper', 'RMSE', 1), ms('AEP1_B_paper', 'MAE', 1), ms('AEP1_B_paper')]);
if (isoT) repRows.push(['ISO-NE 24 h: reported [8]', '631.93', '400.67', '2.70'], [`ISO-NE 24 h: ours (${S['ISONE24_temp'].n} seed${S['ISONE24_temp'].n > 1 ? 's' : ''})`, ms('ISONE24_temp', 'RMSE', 1), ms('ISONE24_temp', 'MAE', 1), ms('ISONE24_temp')]);
body.push(P(`Table II compares our reproduction with the reported values on the AEP 24-h test set. Averaged over five seeds, our LSTM-SC reaches a MAPE of ${ms(B)}%, which is ${gapMean >= 0 ? f2(gapMean) + ' points above' : f2(-gapMean) + ' points below'} the reported 3.46%. The seeds range from ${f2(S[B].MAPE_min)}% to ${f2(S[B].MAPE_max)}%, so ${S[B].MAPE_min <= 3.46 ? 'the reported value lies inside the range of our individual runs' : 'even our best run does not reach the reported value'}. RMSE behaves similarly (${ms(B, 'RMSE', 1)} MW vs. 731.30 MW). All seeds clearly beat persistence (${f2(BL['Persistence (last 24 h)'].MAPE)}%) and ridge regression (${f2(BL['Ridge regression (same inputs)'].MAPE)}%), confirming that the network learns far more than the daily pattern.`));
body.push(...TABLE('AEP Test Results: Reported vs. Reproduced', ['Model / run', 'RMSE (MW)', 'MAE (MW)', 'MAPE (%)'], repRows, [1900, 1050, 1050, 1000], { highlight: [1], note: 'Std is the sample standard deviation over seeds. Ensemble = mean of the five seed forecasts. All rows use the same 12,082 test windows.' }));
body.push(P(`**Explaining the gap.** We see four causes, in decreasing order of importance. (1) *Run-to-run variance:* the reported number comes from one run, while our seed spread (std ${f3(S[B].MAPE_std)} points) is of the same order as the differences between competing models in [8]; a single run can therefore land anywhere in this band. (2) *Framework details:* PyTorch and TensorFlow differ in weight initialisation streams, numerical kernels and the redundant LSTM bias, so even identical hyper-parameters give different trajectories. (3) *Compute-driven early stopping:* we stop a stage after 6 epochs without improvement, while the notebooks always run 30; in the released logs the selected checkpoints come from epochs 17 and 20, so this mainly removes epochs that would not have been selected, but it can occasionally cut off a late improvement. (4) *Undocumented choices:* Table I shows that the architecture in the paper differs from the code, so a reader working from the paper alone would build a different model. Overall we consider the AEP result **${Math.abs(gapMean) < 2 * S[B].MAPE_std + 0.1 ? 'reproduced within run-to-run variation' : 'only partly reproduced'}**: the model is accurate and clearly beats simple baselines, and the reported 3.46% ${S[B].MAPE_min <= 3.46 && 3.46 <= S[B].MAPE_max ? 'is a typical single run of the method' : (gapMean > 0 ? 'is at the optimistic end of what the method achieves' : 'is, if anything, slightly pessimistic')}. Averaging the five seed forecasts (an ensemble) lowers MAPE further to ${f2(ens(B).MAPE)}%, a cheap gain that the original paper does not use.`));
body.push(P(`Fig. 3 shows typical learning curves. The validation loss stops improving after roughly ten epochs of stage 1, and stage 2 (smaller learning rate, larger batch) gives a small further drop, which matches the purpose of the authors' fine-tuning step.`));
body.push(...FIGURE('fig3_curves.png', 'Training and validation MAE (scaled) for seed 1 of the paper model (B) and of the model with next-day temperature (C2). Dotted lines mark the start of stage 2 (lr 10^−4^, batch 256).'));

// ---- VI. Improvement
body.push(H1('Proposed Improvement and Results'));
body.push(H2('Ablation'));
const abRows = [A, B, E, C, Dn, C2, 'AEP24_C3_tempahead_noisytrain'].filter(has).map(c => [({ [A]: 'A: load only', [B]: 'B: load + calendar (paper)', [E]: 'E: B without SC modules', [C]: 'C: B + past temperature', [Dn]: 'D: C without SC modules', [C2]: 'C2: C + next-day temperature', 'AEP24_C3_tempahead_noisytrain': 'C3: C2 trained with noisy forecast' })[c],
  String(S[c].n), ms(c, 'RMSE', 1), ms(c, 'MAE', 1), ms(c), (c === B ? '—' : (pct(mean(B), mean(c)) >= 0 ? '−' : '+') + f1(Math.abs(pct(mean(B), mean(c)))) + '%')]);
body.push(P(`Table III and Fig. 4 give the ablation, all on the same test windows. Removing the calendar features (A) ${mean(A) > mean(B) ? `raises MAPE to ${ms(A)}%, so holidays, weekends and seasonal encodings are useful` : `changes MAPE little (${ms(A)}%), so the load history already carries most of the calendar information`}. Adding past temperature (C) gives ${ms(C)}%, ${pastHelps ? `a ${f1(redC)}% relative reduction${S[C].MAPE_max < S[B].MAPE_min ? ', with every seed better than every seed of B' : ''}. Paired by seed, C is better than B in ${pr(C + '_vs_' + B).n_better} of ${pr(C + '_vs_' + B).seeds.length} runs by ${f2(-pr(C + '_vs_' + B).paired_mean)} ± ${f2(pr(C + '_vs_' + B).paired_std)} points, and the day-block bootstrap interval for the difference, [${f2(pr(C + '_vs_' + B).boot_lo)}, ${f2(pr(C + '_vs_' + B).boot_hi)}] points, excludes zero. This is the main improvement of this work. This input needs no weather forecast: temperature is strongly persistent from one day to the next, and the network uses yesterday's temperature profile to anticipate today's heating and cooling demand better than the load history alone allows.` : `a change within the seed spread: the load history over the previous day already reflects the recent weather, so yesterday's temperature adds little.`}`));
body.push(P(`${pastHelps ? 'Giving the network the temperature of the hours being forecast helps further, but this experiment should be read as an **upper bound**: C2 receives the reanalysis temperature of the target hours, as if the day-ahead weather forecast were perfect.' : 'The decisive input is the temperature of the hours being forecast.'} With next-day temperature (C2), MAPE falls to **${ms(C2)}%**, RMSE to ${ms(C2, 'RMSE', 1)} MW and MAE to ${ms(C2, 'MAE', 1)} MW, a ${f1(redC2)}% relative reduction in MAPE over the reproduced paper model${pastHelps ? ` and ${f1(pct(mean(C), mean(C2)))}% below C` : ''}, far larger than the seed spread. The five-seed ensemble of C2 reaches ${f2(ens(C2).MAPE)}%. Section VI-C examines how much of this gain remains when the forecast has realistic errors.`));
body.push(...TABLE('Ablation on the AEP 24-h Test Set (Mean ± Std)', ['Configuration', 'n', 'RMSE (MW)', 'MAE (MW)', 'MAPE (%)', 'ΔMAPE vs. B'], abRows, [1400, 300, 950, 900, 800, 690], { highlight: [abRows.findIndex(r => r[0].startsWith('C2'))], note: 'n = number of seeds. Δ is the relative change of mean MAPE with respect to configuration B (the reproduced paper model). C2 and C3 use the next-day temperature (a perfect forecast in this table; see Table IV for forecast errors).' }));
body.push(...FIGURE('fig4_ablation.png', 'Test MAPE of the ablation configurations (bars: mean over seeds; error bars: ±1 std; dots: individual seeds). E and D are B and C without the split-convolution modules; C3 is C2 trained with simulated forecast errors. The dashed line is the value reported in [8].'));
const verdict = (x, y, sd) => x > y + sd ? 'worse' : (x < y - sd ? 'better' : 'same');
const vE = has(E) ? verdict(mean(E), mean(B), Math.max(S[B].MAPE_std, S[E].MAPE_std)) : 'same';
const vD = verdict(mean(Dn), mean(C), Math.max(S[C].MAPE_std, S[Dn].MAPE_std));
const word = { worse: 'higher', better: 'lower', same: 'about the same' };
body.push(P(`**Is the split-convolution part needed?** The central design claim of [8] is that placing SC modules after the LSTM layers improves accuracy. Configurations E and D test this: they remove both SC modules from B and from C, leaving the two LSTM layers and the dense output. Without temperature, E reaches ${ms(E)}% against ${f2(mean(B))}% for B (paired difference ${f2(pr(E + '_vs_' + B).paired_mean)} ± ${f2(pr(E + '_vs_' + B).paired_std)} points, ${pr(E + '_vs_' + B).n_better}/${pr(E + '_vs_' + B).seeds.length} seeds better; bootstrap interval [${f2(pr(E + '_vs_' + B).boot_lo)}, ${f2(pr(E + '_vs_' + B).boot_hi)}]). With temperature, D reaches ${ms(Dn)}% against ${f2(mean(C))}% for C (${pr(Dn + '_vs_' + C).n_better}/${pr(Dn + '_vs_' + C).seeds.length} seeds better; interval [${f2(pr(Dn + '_vs_' + C).boot_lo)}, ${f2(pr(Dn + '_vs_' + C).boot_hi)}]) while training about ${Math.round(S[C].per_seed.reduce((a, r) => a + r.minutes, 0) / S[C].n / (S[Dn].per_seed.reduce((a, r) => a + r.minutes, 0) / S[Dn].n))} times faster. On AEP and under our training setup, therefore, the SC modules did not improve accuracy; the plain LSTM was as good or slightly better. This is consistent with the comparison table of [8], where a plain LSTM is listed at 3.39% on AEP, and the effect of the inputs (−${f2(-pr(C + '_vs_' + B).paired_mean)} points for temperature) is several times larger than that of the architecture. We do not generalise this beyond AEP: removing the SC modules also cuts the parameter count about ${Math.round(S[C].params / S[Dn].params)}-fold (${S[Dn].params.toLocaleString('en-US')} vs. ${S[C].params.toLocaleString('en-US')}), D was run with only ${S[Dn].n} seeds, and a parameter-matched comparison would be needed to separate the effect of the SC structure from that of model size.`));
body.push(H2('Where does the gain come from?'));
const lead1B = leadB[0], lead24B = leadB[23], lead1C2 = leadC2[0], lead24C2 = leadC2[23];
body.push(P(`Fig. 5a shows MAPE by lead hour. For the paper model the error grows from ${f2(lead1B)}% one hour ahead to ${f2(lead24B)}% at 24 h, as uncertainty accumulates. With next-day temperature the curve is ${f2(lead1C2)}% at 1 h and ${f2(lead24C2)}% at 24 h: the benefit is small for the first hours, which depend mostly on the current load, and grows with the lead time, exactly where the load history becomes less informative. Fig. 5b shows that the largest relative gains occur in ${monthName[monthGain[0][0]]}, ${monthName[monthGain[1][0]]} and ${monthName[monthGain[2][0]]} (${f1(monthGain[0][1])}%, ${f1(monthGain[1][1])}% and ${f1(monthGain[2][1])}%), months dominated by heating or cooling demand. Fig. 6 shows the test week in which the two models differ most (week from ${S.week_start}): the paper model, which sees only load and calendar, misses the day-to-day changes in demand caused by the weather, while the weather-informed model follows them closely.`));
body.push(...FIGURE('fig5_lead_month.png', '(a) Test MAPE versus forecast lead time. (b) Test MAPE by calendar month of the target hour. Curves are means over the seeds of each configuration.'));
body.push(...FIGURE('fig6_week.png', `Day-ahead forecasts issued at midnight for the seven test days starting ${S.week_start}, the week with the largest difference between the two models: actual load, the reproduced paper model (B) and the model with next-day temperature (C2), each averaged over its seeds.`));
body.push(H2('Robustness to temperature-forecast error'));
const ND = S.noise_C2_daily || {}, N3 = S.noise_C3 || {}, N3d = S.noise_C3_daily || {};
const C3 = 'AEP24_C3_tempahead_noisytrain', hasC3 = has(C3) && N3d['0'];
const nRows = ['0', '1', '2', '3'].filter(k => noise[k]).map(k => [k === '0' ? '0 (perfect)' : `${k} °C`, `${f2(noise[k].mean)}`, ND[k] ? `${f2(ND[k].mean)}` : '—', ...(hasC3 ? [`${f2(N3d[k].mean)}`] : [])]);
body.push(P(`The perfect next-day temperature used in C2 is optimistic: real day-ahead temperature forecasts have errors of roughly 1–3 °C. Following the noise test of [8], we perturb only the next-day temperature input of the trained models at test time with zero-mean Gaussian noise of standard deviation 1, 2 or 3 °C, using two error models: *hourly* noise, independent for every hour, and *daily* noise, one error shared by all hours of a calendar day. Daily noise mimics a forecast that is too warm or too cold for a whole day and is the realistic, harder case.`));
body.push(P(`Table IV shows that C2 is robust to hourly noise (${N(2)}% at 2 °C) but sensitive to daily errors: ${f2(ND['1'].mean)}% at 1 °C, ${f2(ND['2'].mean)}% at 2 °C and ${f2(ND['3'].mean)}% at 3 °C${ND['3'].mean > mean(B) ? ', which is worse than the paper model' : ''}. The reason is that C2 was trained on perfect temperatures and therefore trusts them completely. ${hasC3 ? `We fix this with a simple change, configuration **C3**: the same model trained with a day-long N(0, 2 °C) error added to the next-day temperature in the training and validation sets, so that it learns to rely on the forecast only as much as it deserves. C3 gives ${ms(C3)}% with a perfect forecast and ${f2(N3d['1'].mean)}%, ${f2(N3d['2'].mean)}% and ${f2(N3d['3'].mean)}% under 1, 2 and 3 °C daily errors, ${N3d['3'].mean < mean(B) ? 'better than the paper model in every case' : 'degrading much more gracefully than C2'}. With realistic forecast errors of 1–2 °C, the weather-informed model therefore lowers MAPE from ${f2(mean(B))}% to about ${f2(N3d['1'].mean)}–${f2(N3d['2'].mean)}%, and when no forecast is available, past temperature alone (C) still gives ${f2(mean(C))}%.` : 'Training with noisy forecasts is the natural fix.'}`));
body.push(...TABLE('MAPE (%) under Simulated Temperature-Forecast Error', ['Noise std', 'C2, hourly', 'C2, daily', ...(hasC3 ? ['C3, daily'] : [])], nRows, hasC3 ? [1300, 1150, 1150, 1150] : [1500, 1400, 1400], { note: `Noise is added at test time to the next-day temperature input only; means over ${noise['0'] ? noise['0'].n : 0} (C2) and ${hasC3 ? S[C3].n : 0} (C3) seeds. For comparison: B (paper) = ${f2(mean(B))}%, C (past temperature only) = ${f2(mean(C))}%.` }));
if (isoT && isoN) {
  body.push(H2('Check on ISO-NE'));
  const nI = S['ISONE24_temp'].n;
  body.push(P(`As a second check we ran the paper model on the authors' ISO-NE splits, which include a temperature column, ${nI > 1 ? `with ${nI} seeds` : 'with one seed because of the compute budget'}. LSTM-SC gives ${ms('ISONE24_temp')}% MAPE with temperature (reported: 2.70%) and ${ms('ISONE24_notemp')}% without it (reported: 2.90%) [8]. ${mean('ISONE24_notemp') > mean('ISONE24_temp') ? `Both values match the paper closely, and the effect of temperature (${f1(pct(mean('ISONE24_notemp'), mean('ISONE24_temp')))}% lower MAPE with it) has the same size and direction as reported, which supports our AEP finding that weather is the key missing input there.` : 'In our run the effect of temperature is within the run-to-run spread.'}`));
}

// ---- VII. Conclusion
body.push(H1('Conclusion'));
body.push(P(`We independently re-implemented LSTM-SC [8] in PyTorch and trained it with five seeds on the authors' AEP splits. The model reaches ${ms(B)}% MAPE for 24-h-ahead forecasting, compared with the single-run 3.46% reported. ${Math.abs(gapMean) < 2 * S[B].MAPE_std + 0.1 ? 'The result is therefore reproduced within run-to-run variation, and' : 'The reported value is therefore somewhat optimistic, and'} the seed-to-seed spread is as large as the gaps between competing models in the original comparison, which shows why single-run rankings should be read with care. We also found that the published description differs from the released code in several respects.`));
body.push(P(`The main improvement is simple and needs no weather forecast: adding the temperature observed over the previous 24 hours lowers MAPE from ${f2(mean(B))}% to ${f2(mean(C))}% (${f1(redC)}% relative), and the gain holds for every seed (${f2(pr(C + '_vs_' + B).paired_mean)} ± ${f2(pr(C + '_vs_' + B).paired_std)} points) with a day-block bootstrap interval that excludes zero. Its mean absolute error falls from ${f1(mean(B, 'MAE'))} MW to ${f1(mean(C, 'MAE'))} MW, which is operationally meaningful for a system whose hourly load reaches about 26 GW. As an upper bound, a perfect next-day temperature forecast would lower MAPE to ${f2(mean(C2))}%; a model that uses a real forecast must, however, be trained with realistic forecast errors, and when it is (C3) it keeps ${Nd3(1)}–${Nd3(2)}% MAPE under day-long errors of 1–2 °C.`));
body.push(P(`On AEP and in our setup, removing the split-convolution modules did not reduce accuracy (${f2(mean(E))}% vs. ${f2(mean(B))}% without temperature, ${f2(mean(Dn))}% vs. ${f2(mean(C))}% with it). Because this also changes the model size and some runs used few seeds, we read it as evidence that the inputs matter more than the hybrid architecture *for this dataset*, not as a general verdict on split convolution.`));
body.push(P(`**Limitations and future work.** Our next-day temperature comes from reanalysis rather than archived forecasts, and a four-city mean only approximates the weather over AEP's area. Each run was limited to two CPU cores with early stopping, and some secondary configurations (A, D, C3, ISO-NE) were run with fewer than five seeds. Future work includes training with archived numerical weather forecasts, population-weighted temperature, humidity and other weather inputs, and probabilistic (quantile) forecasts, which [8] also lists as future work.`));
body.push(P(`**Code and data availability.** The code, the aligned temperature series, all per-seed results and the scripts that produce every table and figure are available at https://github.com/mussambaroukmussa/lstmsc-reproduction.`, { before: 60 }));

// ---- Appendix: per-seed results
body.push(new Paragraph({ children: [new TextRun({ text: 'Appendix: Per-Seed Test Results', font: TNR, size: 20, smallCaps: true })], alignment: AlignmentType.CENTER, spacing: { before: 200, after: 60 }, keepNext: true }));
body.push(P(`Table V lists the test MAPE of every run so that each mean ± std in the paper can be recomputed. The per-seed JSON files (metrics and learning curves) and test predictions are included in the code repository.`));
{
  const cfgA = [[A, 'A'], [B, 'B'], [E, 'E'], [C, 'C'], [Dn, 'D'], [C2, 'C2'], ['AEP24_C3_tempahead_noisytrain', 'C3']].filter(([c]) => has(c));
  const seedRows = [1, 2, 3, 4, 5].map(sd => [String(sd), ...cfgA.map(([c]) => { const r = S[c].per_seed.find(x => x.seed === sd); return r ? f3(r.MAPE) : '—'; })]);
  seedRows.push(['Mean', ...cfgA.map(([c]) => f3(mean(c)))], ['Std', ...cfgA.map(([c]) => S[c].n > 1 ? f3(S[c].MAPE_std) : '—')]);
  const w = Math.floor(4300 / cfgA.length);
  body.push(...TABLE('Test MAPE (%) of Every Run (AEP, 24 h ahead)', ['Seed', ...cfgA.map(([, l]) => l)], seedRows, [700, ...cfgA.map(() => w)], { note: '— = not run (compute budget). B is the reproduced paper model; E and D are B and C without the split-convolution modules.' }));
}

// ---- References
const refs = [
  'H. S. Hippert, C. E. Pedreira, and R. C. Souza, "Neural networks for short-term load forecasting: A review and evaluation," *IEEE Trans. Power Syst.*, vol. 16, no. 1, pp. 44–55, Feb. 2001.',
  'T. Hong and S. Fan, "Probabilistic electric load forecasting: A tutorial review," *Int. J. Forecasting*, vol. 32, no. 3, pp. 914–938, 2016.',
  'S. Hochreiter and J. Schmidhuber, "Long short-term memory," *Neural Comput.*, vol. 9, no. 8, pp. 1735–1780, 1997.',
  'W. Kong, Z. Y. Dong, Y. Jia, D. J. Hill, Y. Xu, and Y. Zhang, "Short-term residential load forecasting based on LSTM recurrent neural network," *IEEE Trans. Smart Grid*, vol. 10, no. 1, pp. 841–851, Jan. 2019.',
  'H. Hewamalage, C. Bergmeir, and K. Bandara, "Recurrent neural networks for time series forecasting: Current status and future directions," *Int. J. Forecasting*, vol. 37, no. 1, pp. 388–427, 2021.',
  'M. Alhussein, K. Aurangzeb, and S. I. Haider, "Hybrid CNN-LSTM model for short-term individual household load forecasting," *IEEE Access*, vol. 8, pp. 180544–180557, 2020.',
  'S. H. Rafi, Nahid-Al-Masood, S. R. Deeba, and E. Hossain, "A short-term load forecasting method using integrated CNN and LSTM network," *IEEE Access*, vol. 9, pp. 32436–32448, 2021.',
  'I. Ullah, S. M. Hasanat, K. Aurangzeb, M. Alhussein, M. Rizwan, and M. S. Anwar, "Multi-horizon short-term load forecasting using hybrid of LSTM and modified split convolution," *PeerJ Comput. Sci.*, vol. 9, Art. no. e1487, 2023, doi: 10.7717/peerj-cs.1487.',
  'C. Szegedy *et al.*, "Going deeper with convolutions," in *Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2015, pp. 1–9.',
  'X. Bouthillier, C. Laurent, and P. Vincent, "Unreproducible research is reproducible," in *Proc. 36th Int. Conf. Mach. Learn. (ICML)*, 2019, pp. 725–734.',
  'J. Pineau *et al.*, "Improving reproducibility in machine learning research (A report from the NeurIPS 2019 reproducibility program)," *J. Mach. Learn. Res.*, vol. 22, no. 164, pp. 1–20, 2021.',
  'S. Ryu, J. Noh, and H. Kim, "Deep neural network based demand side short term load forecasting," *Energies*, vol. 10, no. 1, Art. no. 3, 2017.',
  'D. L. Marino, K. Amarasinghe, and M. Manic, "Building energy load forecasting using deep neural networks," in *Proc. 42nd Annu. Conf. IEEE Ind. Electron. Soc. (IECON)*, 2016, pp. 7046–7051.',
  'S. Ioffe and C. Szegedy, "Batch normalization: Accelerating deep network training by reducing internal covariate shift," in *Proc. 32nd Int. Conf. Mach. Learn. (ICML)*, 2015, pp. 448–456.',
  'G. Klambauer, T. Unterthiner, A. Mayr, and S. Hochreiter, "Self-normalizing neural networks," in *Adv. Neural Inf. Process. Syst. (NeurIPS)*, vol. 30, 2017.',
  'S. M. Hasanat and I. Ullah, "Multi-horizon short-term load forecasting using hybrid of LSTM and modified split convolution: Code and datasets," v2.0.4, 2023, doi: 10.5281/zenodo.8058687. [Online]. Available: https://github.com/SyedHasnat/Papers',
  'D. P. Kingma and J. Ba, "Adam: A method for stochastic optimization," in *Proc. Int. Conf. Learn. Represent. (ICLR)*, 2015.',
  'R. Mulla, "Hourly energy consumption (PJM)," Kaggle dataset, 2018. [Online]. Available: https://www.kaggle.com/datasets/robikscube/hourly-energy-consumption',
  'NASA Langley Research Center, "Prediction Of Worldwide Energy Resources (POWER) project, hourly API v2," 2026. [Online]. Available: https://power.larc.nasa.gov',
  'R. Gelaro *et al.*, "The Modern-Era Retrospective Analysis for Research and Applications, version 2 (MERRA-2)," *J. Climate*, vol. 30, no. 14, pp. 5419–5454, 2017.',
  'A. Paszke *et al.*, "PyTorch: An imperative style, high-performance deep learning library," in *Adv. Neural Inf. Process. Syst. (NeurIPS)*, vol. 32, 2019, pp. 8024–8035.',
];
body.push(new Paragraph({ children: [new TextRun({ text: 'References', font: TNR, size: 20, smallCaps: true })], alignment: AlignmentType.CENTER, spacing: { before: 200, after: 100 }, keepNext: true }));
refs.forEach((r, i) => body.push(new Paragraph({ children: [new TextRun({ text: `[${i + 1}]`, font: TNR, size: 16 }), new TextRun({ text: '\t', font: TNR, size: 16 }), ...runs(r, { size: 16 })],
  tabStops: [{ type: TabStopType.LEFT, position: 400 }], indent: { left: 400, hanging: 400 }, alignment: AlignmentType.JUSTIFIED, spacing: { after: 30 } })));

// ================= assemble =================
const head = [
  new Paragraph({ children: [new TextRun({ text: title, font: TNR, size: 44 })], alignment: AlignmentType.CENTER, spacing: { after: 200, line: 240, lineRule: LineRuleType.AUTO } }),
  new Paragraph({ children: [new TextRun({ text: 'Mussa Mbarouk Mussa', font: TNR, size: 22 })], alignment: AlignmentType.CENTER }),
  new Paragraph({ children: [new TextRun({ text: 'Department of Electrical Engineering, Cyprus International University, Nicosia, Northern Cyprus', font: TNR, size: 18, italics: true })], alignment: AlignmentType.CENTER }),
  new Paragraph({ children: [new TextRun({ text: 'Student No. 22500798 · mussambaroukmussa@gmail.com', font: TNR, size: 18 })], alignment: AlignmentType.CENTER }),
  new Paragraph({ children: [new TextRun({ text: 'Term paper, Neural Networks Modelling and Applications (Asst. Prof. Dr. Fuat Uyguroğlu), Fall 2026', font: TNR, size: 18 })], alignment: AlignmentType.CENTER, spacing: { after: 240 } }),
];
const doc = new Document({
  creator: 'Mussa Mbarouk Mussa', title,
  numbering: { config: [{ reference: 'bul', levels: [{ level: 0, format: D.LevelFormat.BULLET, text: '•', alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 300, hanging: 200 } } } }] }] },
  styles: { default: { document: { run: { font: TNR, size: 20 } } } },
  sections: [
    { properties: { page: { size: { width: 12240, height: 15840 }, margin: { top: 1080, bottom: 1440, left: 900, right: 900 } } }, children: head },
    { properties: { type: SectionType.CONTINUOUS, column: { count: 2, space: 360, equalWidth: true }, page: { size: { width: 12240, height: 15840 }, margin: { top: 1080, bottom: 1440, left: 900, right: 900 } } },
      footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER, children: [new TextRun({ children: [PageNumber.CURRENT], font: TNR, size: 16 })] })] }) },
      children: [new Paragraph({ children: runs(abstract, { size: 18, bold: true }), alignment: AlignmentType.JUSTIFIED, spacing: { after: 100 } }),
        new Paragraph({ children: runs(indexTerms, { size: 18, bold: true }), alignment: AlignmentType.JUSTIFIED, spacing: { after: 100 } }), ...body] },
  ],
});
Packer.toBuffer(doc).then(b => { const out = path.join(ROOT, 'paper', 'LSTM-SC_Reproduction_Paper_Mussa_Mbarouk_Mussa.docx'); fs.writeFileSync(out, b); console.log('wrote', out); });
