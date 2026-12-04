function out = gen_ris_ofdm_dataset_v4(cfg)
%GEN_RIS_OFDM_DATASET_V4 Statistical IRS-assisted OFDM channel dataset.
%
% Effective channel:
%   H_eff(k,n) = sqrt(Pd)*H_direct(k,n) + sqrt(Pc)*H_cascade(k,n)
%   H_cascade = (1/sqrt(M))*sum_m phi(m)*H_BR,m.*H_RU,m
%
% The RIS phase vector is fixed within each OFDM frame and may change
% between frames. This is a statistical frequency-domain TDL model; it is
% not a geometry/path-loss/waveform-level (CP/ISI/ICI) simulator.
%
% Required/optional configuration fields are initialized below.

if nargin < 1 || isempty(cfg), cfg = struct(); end
cfg = set_default(cfg, 'N', 20000);
cfg = set_default(cfg, 'Nf', 72);
cfg = set_default(cfg, 'Nt', 14);
cfg = set_default(cfg, 'M', 64);
cfg = set_default(cfg, 'scs', 15e3);
cfg = set_default(cfg, 'fs', 1.08e6);
cfg = set_default(cfg, 'Ncp', 16);
cfg = set_default(cfg, 'frequencyOrder', 'centered');
cfg = set_default(cfg, 'variant', 'matched');
cfg = set_default(cfg, 'K_BR_dB', 3);
cfg = set_default(cfg, 'K_RU_dB', 3);
cfg = set_default(cfg, 'K_direct_dB', -Inf);
cfg = set_default(cfg, 'maxDopplerHz', 116);
cfg = set_default(cfg, 'dopplerModel', 'jakes');
cfg = set_default(cfg, 'cascadeToDirect_dB', 0);
cfg = set_default(cfg, 'directBlocked', false);
cfg = set_default(cfg, 'phaseMode', 'random');
cfg = set_default(cfg, 'phaseBits', Inf);
cfg = set_default(cfg, 'groupSize', 1);
cfg = set_default(cfg, 'normalization', 'global');
cfg = set_default(cfg, 'pf', [5 17 29 41 53 65]);
cfg = set_default(cfg, 'pt', [1 4 8 11]);
cfg = set_default(cfg, 'snrList', [0 5 10 15 20]);
cfg = set_default(cfg, 'split', [60 20 20]);
cfg = set_default(cfg, 'seed', 42);
cfg = set_default(cfg, 'verbose', true);

validate_config(cfg);
rng(cfg.seed, 'twister');

N = cfg.N; Nf = cfg.Nf; Nt = cfg.Nt; M = cfg.M;

% Frequency-bin offsets in Hz.
switch lower(cfg.frequencyOrder)
    case 'centered'
        sc = -floor(Nf/2):ceil(Nf/2)-1;
    case 'fft'
        sc = [0:ceil(Nf/2)-1, -floor(Nf/2):-1];
    otherwise
        error('frequencyOrder must be ''centered'' or ''fft''.');
end
freqHz = sc(:) * cfg.scs;

% EPA-like matched delay profile (delays in seconds, powers in dB).
[delaysSec, pdpDb] = get_delay_profile(cfg.variant, cfg.fs);
pdp = 10.^(pdpDb(:)/10);
pdp = pdp / sum(pdp);

% OFDM symbol spacing including CP.
Tsym = (Nf + cfg.Ncp) / cfg.fs;
timeSec = (0:Nt-1) * Tsym;

% Direct/cascaded average-power allocation.
if cfg.directBlocked
    Pdirect = 0;
    Pcascade = 1;
else
    ratio = 10^(cfg.cascadeToDirect_dB/10); % Pcascade/Pdirect
    Pdirect = 1/(1+ratio);
    Pcascade = ratio/(1+ratio);
end

% Balanced SNR assignment, then randomized across samples.
SNR_DB = zeros(N,1,'single');
for i = 1:N
    SNR_DB(i) = cfg.snrList(mod(i-1, numel(cfg.snrList))+1);
end
SNR_DB = SNR_DB(randperm(N));

% Random, fixed, or DFT-like phase configurations.
fixedPhi = generate_ris_phase(cfg, 1, M);

% Store complex channels as two real single-precision planes.
H_TRUE   = zeros(N,2,Nf,Nt,'single');
H_DIRECT = zeros(N,2,Nf,Nt,'single');
H_RIS    = zeros(N,2,Nf,Nt,'single');
RIS_PHASES = zeros(N,M,'single');

if cfg.verbose
    fprintf('Generating %d IRS-OFDM samples: %d subcarriers x %d symbols, M=%d...\n', N,Nf,Nt,M);
    fprintf('Normalization: %s | phase mode: %s | SNRs: %s dB\n', cfg.normalization,cfg.phaseMode,mat2str(cfg.snrList));
end

for i = 1:N
    % Direct link.
    if Pdirect > 0
        nuD = sample_doppler(cfg.maxDopplerHz, cfg.dopplerModel);
        Hd = generate_rician_tdl(freqHz, timeSec, delaysSec, pdp, cfg.K_direct_dB, nuD);
        Hdirect = sqrt(Pdirect) * Hd;
    else
        Hdirect = complex(zeros(Nf,Nt));
    end

    % One BS-to-RIS and one RIS-to-user channel for every RIS element.
    % The 1/sqrt(M) factor is the chosen normalization convention.
    Hcascade = complex(zeros(Nf,Nt));
    phi = generate_ris_phase(cfg, i, M, fixedPhi);
    for m = 1:M
        nuBR = sample_doppler(cfg.maxDopplerHz, cfg.dopplerModel);
        nuRU = sample_doppler(cfg.maxDopplerHz, cfg.dopplerModel);
        Hbr = generate_rician_tdl(freqHz, timeSec, delaysSec, pdp, cfg.K_BR_dB, nuBR);
        Hru = generate_rician_tdl(freqHz, timeSec, delaysSec, pdp, cfg.K_RU_dB, nuRU);
        Hcascade = Hcascade + phi(m) .* (Hbr .* Hru);
    end
    Hcascade = Hcascade / sqrt(M);
    Hris = sqrt(Pcascade) * Hcascade;
    Heff = Hdirect + Hris;

    % Per-sample normalization scales all components by the same factor.
    if strcmpi(cfg.normalization,'perSample')
        samplePower = mean(abs(Heff(:)).^2);
        scale = sqrt(max(samplePower, eps));
        Heff = Heff / scale;
        Hdirect = Hdirect / scale;
        Hris = Hris / scale;
    end

    H_TRUE(i,1,:,:) = reshape(single(real(Heff)), [1 1 Nf Nt]);
    H_TRUE(i,2,:,:) = reshape(single(imag(Heff)), [1 1 Nf Nt]);
    H_DIRECT(i,1,:,:) = reshape(single(real(Hdirect)), [1 1 Nf Nt]);
    H_DIRECT(i,2,:,:) = reshape(single(imag(Hdirect)), [1 1 Nf Nt]);
    H_RIS(i,1,:,:) = reshape(single(real(Hris)), [1 1 Nf Nt]);
    H_RIS(i,2,:,:) = reshape(single(imag(Hris)), [1 1 Nf Nt]);
    RIS_PHASES(i,:) = single(angle(phi));

    if cfg.verbose && (mod(i,max(1,floor(N/20)))==0 || i==N)
        fprintf('  %5d / %5d samples (%.1f%%)\n',i,N,100*i/N);
    end
end

% Split indices are generated before global normalization, and the global
% scale is estimated from TRAINING samples only (no validation/test leakage).
[trainIdx, valIdx, testIdx] = make_split(N, cfg.split);

globalScale = 1;
if strcmpi(cfg.normalization,'global')
    Htrain = complex(double(H_TRUE(trainIdx,1,:,:)), double(H_TRUE(trainIdx,2,:,:)));
    globalPower = mean(abs(Htrain(:)).^2);
    globalScale = sqrt(max(globalPower, eps));
    H_TRUE = H_TRUE ./ single(globalScale);
    H_DIRECT = H_DIRECT ./ single(globalScale);
    H_RIS = H_RIS ./ single(globalScale);
elseif strcmpi(cfg.normalization,'none')
    globalPower = NaN;
elseif strcmpi(cfg.normalization,'perSample')
    globalPower = NaN;
else
    error('normalization must be global, perSample, or none.');
end

% Extract clean channel values at pilot locations and add complex AWGN.
% X_LS layout: [N, 2, numel(pf), numel(pt)].
Npf = numel(cfg.pf); Npt = numel(cfg.pt);
X_LS = zeros(N,2,Npf,Npt,'single');
for i = 1:N
    Hc = complex(double(squeeze(H_TRUE(i,1,:,:))), double(squeeze(H_TRUE(i,2,:,:))));
    Hpilot = Hc(cfg.pf, cfg.pt);
    signalPower = mean(abs(Hc(:)).^2);
    snrLin = 10^(double(SNR_DB(i))/10);
    switch lower(cfg.normalization)
        case 'global'
            noiseVariance = 10^(-double(SNR_DB(i))/10); % global training power ~= 1
        case 'persample'
            noiseVariance = 10^(-double(SNR_DB(i))/10); % each frame power ~= 1
        case 'none'
            noiseVariance = signalPower * 10^(-double(SNR_DB(i))/10);
    end
    noise = sqrt(noiseVariance/2) .* (randn(size(Hpilot)) + 1j*randn(size(Hpilot)));
    Ypilot = Hpilot + noise;
    X_LS(i,1,:,:) = reshape(single(real(Ypilot)),[1 1 Npf Npt]);
    X_LS(i,2,:,:) = reshape(single(imag(Ypilot)),[1 1 Npf Npt]);
end

% Coordinates are [frequency-index, time-index], zero-based, with time
% varying fastest when flattened: matches permute(...,[B,F,T,C]).reshape.
[PT,PF] = ndgrid(cfg.pt-1, cfg.pf-1);
pilot_coordinates = [PF(:), PT(:)];

meta = struct();
meta.cfg = cfg;
meta.frequency_Hz = freqHz;
meta.delays_sec = delaysSec;
meta.pdp_db = pdpDb;
meta.pdp_linear_normalized = pdp;
meta.pf = cfg.pf;
meta.pt = cfg.pt;
meta.pilot_coordinates = pilot_coordinates;
meta.P_direct = Pdirect;
meta.P_cascade = Pcascade;
meta.global_scale = globalScale;
meta.global_training_power_before_scale = globalPower;
meta.symbol_duration_sec = Tsym;
meta.channel_model = 'Statistical Rician TDL frequency-domain IRS-assisted OFDM';
meta.cascade_convention = 'sum(phi_m .* H_BR_m .* H_RU_m)/sqrt(M)';
meta.note = ['No geometry-based path loss, spatial correlation, path-dependent Doppler, ', ...
             'or waveform-level CP/ISI/ICI is modeled.'];

out = struct();
out.X_LS = X_LS;
out.H_TRUE = H_TRUE;
out.H_DIRECT = H_DIRECT;
out.H_RIS = H_RIS;
out.RIS_PHASES = RIS_PHASES;
out.SNR_DB = SNR_DB;
out.trainIdx = trainIdx(:);
out.valIdx = valIdx(:);
out.testIdx = testIdx(:);
out.meta = meta;

if cfg.verbose
    fprintf('Dataset generation complete.\n');
    fprintf('  X_LS:   %s\n', mat2str(size(X_LS)));
    fprintf('  H_TRUE: %s\n', mat2str(size(H_TRUE)));
    fprintf('  Split:  %d / %d / %d\n',numel(trainIdx),numel(valIdx),numel(testIdx));
    if strcmpi(cfg.normalization,'global')
        Htr = complex(double(H_TRUE(trainIdx,1,:,:)),double(H_TRUE(trainIdx,2,:,:)));
        fprintf('  Mean normalized training channel power: %.6f\n',mean(abs(Htr(:)).^2));
    end
end
end

% -------------------------------------------------------------------------
function cfg = set_default(cfg, name, value)
if ~isfield(cfg,name) || isempty(cfg.(name)), cfg.(name) = value; end
end

function validate_config(cfg)
assert(cfg.N>0 && cfg.N==floor(cfg.N),'N must be a positive integer.');
assert(cfg.Nf>0 && cfg.Nt>0 && cfg.M>0,'Nf, Nt and M must be positive.');
assert(all(cfg.pf>=1 & cfg.pf<=cfg.Nf) && numel(unique(cfg.pf))==numel(cfg.pf),'Invalid pf pilot indices.');
assert(all(cfg.pt>=1 & cfg.pt<=cfg.Nt) && numel(unique(cfg.pt))==numel(cfg.pt),'Invalid pt pilot indices.');
assert(abs(sum(cfg.split)-100)<1e-9 && all(cfg.split>=0),'split must sum to 100.');
assert(~isempty(cfg.snrList),'snrList cannot be empty.');
assert(cfg.groupSize>=1 && cfg.groupSize==floor(cfg.groupSize),'groupSize must be a positive integer.');
assert(isinf(cfg.phaseBits) || (cfg.phaseBits>=1 && cfg.phaseBits==floor(cfg.phaseBits)),'phaseBits must be Inf or a positive integer.');
end

function [delaysSec,pdpDb] = get_delay_profile(variant,fs)
switch lower(variant)
    case 'matched'
        delaysSec = [0 30 70 90 110 190 410] * 1e-9;
        pdpDb = [0 -1 -2 -3 -8 -17.2 -20.8];
    case 'hard'
        Ts = 1/fs;
        L = 8;
        delaysSec = (0:L-1)*Ts;
        pdpDb = -3*(0:L-1);
    otherwise
        error('variant must be matched or hard.');
end
end

function H = generate_rician_tdl(freqHz,timeSec,delaysSec,pdp,KdB,nu)
% One complex Gaussian coefficient per tap, with a Rician LOS component
% on the first/strongest tap. A common Doppler shift is used for this link.
Nf = numel(freqHz); Nt = numel(timeSec);
L = numel(delaysSec);
H = complex(zeros(Nf,Nt));
if isinf(KdB) && KdB < 0
    K = 0;
else
    K = 10^(KdB/10);
end
for ell = 1:L
    z = (randn + 1j*randn)/sqrt(2);
    if ell==1 && K>0
        losPhase = exp(1j*2*pi*rand);
        a = sqrt(K/(K+1))*losPhase + sqrt(1/(K+1))*z;
    else
        a = z;
    end
    freqResponse = exp(-1j*2*pi*freqHz*delaysSec(ell));
    timeResponse = exp(1j*2*pi*nu*timeSec);
    H = H + sqrt(pdp(ell))*a*(freqResponse*timeResponse);
end
end

function nu = sample_doppler(fd,model)
if fd<=0, nu=0; return; end
switch lower(model)
    case 'jakes'
        nu = fd*cos(2*pi*rand); % arcsine Doppler marginal
    case 'uniform'
        nu = fd*(2*rand-1);
    otherwise
        error('dopplerModel must be jakes or uniform.');
end
end

function phi = generate_ris_phase(cfg,i,M,fixedPhi)
if nargin<4, fixedPhi=[]; end
switch lower(cfg.phaseMode)
    case 'random'
        theta = 2*pi*rand(1,M);
    case 'fixed'
        if isempty(fixedPhi)
            theta = zeros(1,M);
        else
            theta = angle(fixedPhi);
        end
    case 'dft'
        m = 0:M-1;
        theta = 2*pi*mod((i-1).*m,M)/M;
    otherwise
        error('phaseMode must be random, fixed, or dft.');
end
% Apply common phase within groups of adjacent RIS elements, if requested.
if cfg.groupSize>1
    for first = 1:cfg.groupSize:M
        last = min(M,first+cfg.groupSize-1);
        theta(first:last) = theta(first);
    end
end
if isfinite(cfg.phaseBits)
    theta = quantize_phase(theta,cfg.phaseBits);
end
phi = exp(1j*theta);
end

function thetaQ = quantize_phase(theta,bits)
levels = 2^bits;
step = 2*pi/levels;
thetaQ = mod(round(mod(theta,2*pi)/step)*step,2*pi);
end

function [trainIdx,valIdx,testIdx] = make_split(N,splitPct)
perm = randperm(N);
nTrain = floor(N*splitPct(1)/100);
nVal = floor(N*splitPct(2)/100);
nTest = N-nTrain-nVal;
trainIdx = perm(1:nTrain);
valIdx = perm(nTrain+1:nTrain+nVal);
testIdx = perm(nTrain+nVal+1:nTrain+nVal+nTest);
end
