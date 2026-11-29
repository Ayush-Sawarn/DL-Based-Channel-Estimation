function generate_robustness_dataset(pilotCount, scenario, outputFile, samplesPerSnr)
%GENERATE_ROBUSTNESS_DATASET Create a test-only MATLAB set for AttRNet/PACE-Net.
%
% Scenarios are EPA2, EPA4, and EPA7. EPA2/EPA4 use the first 2/4
% standard EPA taps as custom profiles. EPA7 uses LTE Toolbox's standard
% profile. All scenarios use the maximum Doppler derived from the
% paper's 50 km/h speed and 2.5 GHz carrier (about 115.82 Hz). The paper
% does not specify its EPA2/EPA4 construction; this assumption is recorded
% in the generated metadata.
%
% The output is a test-only v7.3 MAT file with X_LS [sample,real_imag,Pf,Pt],
% H_TRUE [sample,real_imag,72,14], and SNR_DB. The SNRs are grouped, with
% samplesPerSnr independent samples at each of 0, 5, 10, 15, and 20 dB.
%
% Example:
%   generate_robustness_dataset(24, 'EPA7', 'data/robustness/EPA7_24.mat')

    arguments
        pilotCount (1,1) double {mustBeMember(pilotCount,[24 48])}
        scenario (1,:) char {mustBeMember(scenario,{'EPA2','EPA4','EPA7'})}
        outputFile (1,:) char
        samplesPerSnr (1,1) double {mustBeInteger,mustBePositive} = 800
    end

    assert(exist('lteFadingChannel','file') == 2, ...
        'Run this function in MATLAB with LTE Toolbox enabled.');

    nSubcarriers = 72;
    nSymbols = 14;
    subcarrierSpacingHz = 15e3;
    carrierFrequencyHz = 2.5e9;
    receiverSpeedKmh = 50;
    cpLength = 16;
    sampleRateHz = nSubcarriers * subcarrierSpacingHz;
    maximumDopplerHz = (receiverSpeedKmh / 3.6) * carrierFrequencyHz / 299792458;
    snrValuesDb = [0 5 10 15 20];
    numSamples = samplesPerSnr * numel(snrValuesDb);
    snrDbPerSample = repelem(snrValuesDb, samplesPerSnr).';
    baseSeed = 92025;

    %% Pilot grid matches the existing baseline checkpoint input dimensions.
    nPilotTime = 4;
    nPilotFrequency = pilotCount / nPilotTime;
    pilotRows = round(linspace(1, nSubcarriers, nPilotFrequency));
    pilotColumns = round(linspace(1, nSymbols, nPilotTime));

    %% Configure the requested propagation profile.
    epaDelaysNs = [0 30 70 90 110 190 410];
    epaGainsDb = [0 -1 -2 -3 -8 -17.2 -20.8];
    channel = struct;
    switch scenario
        case 'EPA2'
            channel.DelayProfile = 'Custom';
            channel.PathDelays = epaDelaysNs(1:2) * 1e-9;
            channel.AveragePathGaindB = epaGainsDb(1:2);
        case 'EPA4'
            channel.DelayProfile = 'Custom';
            channel.PathDelays = epaDelaysNs(1:4) * 1e-9;
            channel.AveragePathGaindB = epaGainsDb(1:4);
        case 'EPA7'
            channel.DelayProfile = 'EPA';
    end
    channel.NRxAnts = 1;
    channel.DopplerFreq = maximumDopplerHz;
    channel.MIMOCorrelation = 'Low';
    channel.SamplingRate = sampleRateHz;
    channel.InitTime = 0;
    channel.InitPhase = 'Random';
    channel.ModelType = 'GMEDS';
    channel.NTerms = 16;
    channel.NormalizeTxAnts = 'On';
    channel.NormalizePathGains = 'On';

    X_LS = zeros(numSamples, 2, nPilotFrequency, nPilotTime, 'single');
    H_TRUE = zeros(numSamples, 2, nSubcarriers, nSymbols, 'single');

    channel.Seed = baseSeed;
    [~, channelInfo] = lteFadingChannel(channel, zeros(nSubcarriers + cpLength,1));
    channelFilterDelay = channelInfo.ChannelFilterDelay;

    rng(baseSeed, 'twister');
    fprintf('Generating %d %s test samples (%d pilots) -> %s\n', ...
        numSamples, scenario, pilotCount, outputFile);
    for sampleIndex = 1:numSamples
        qpskIndices = randi([0 3], nSubcarriers, nSymbols);
        transmittedGrid = exp(1i * (pi/4 + (pi/2) * qpskIndices));
        txWaveform = ofdmModulate(transmittedGrid, nSubcarriers, cpLength);

        channel.Seed = baseSeed + sampleIndex - 1;
        paddedTx = [txWaveform; zeros(channelFilterDelay + nSubcarriers + cpLength, 1)];
        rxWithDelay = lteFadingChannel(channel, paddedTx);
        rxWaveform = rxWithDelay(channelFilterDelay + (1:numel(txWaveform)));
        receivedGridClean = ofdmDemodulate(rxWaveform, nSubcarriers, cpLength, nSymbols);
        hClean = receivedGridClean ./ transmittedGrid;

        snrDb = snrDbPerSample(sampleIndex);
        noiseSigma = sqrt(10^(-snrDb / 10) / 2);
        receivedGrid = receivedGridClean + noiseSigma * ...
            (randn(nSubcarriers,nSymbols) + 1i*randn(nSubcarriers,nSymbols));
        hLsPilots = receivedGrid(pilotRows,pilotColumns) ./ ...
            transmittedGrid(pilotRows,pilotColumns);

        X_LS(sampleIndex,1,:,:) = reshape(single(real(hLsPilots)), [1 1 nPilotFrequency nPilotTime]);
        X_LS(sampleIndex,2,:,:) = reshape(single(imag(hLsPilots)), [1 1 nPilotFrequency nPilotTime]);
        H_TRUE(sampleIndex,1,:,:) = reshape(single(real(hClean)), [1 1 nSubcarriers nSymbols]);
        H_TRUE(sampleIndex,2,:,:) = reshape(single(imag(hClean)), [1 1 nSubcarriers nSymbols]);

        if mod(sampleIndex, 500) == 0 || sampleIndex == numSamples
            fprintf('  %d / %d samples complete\n', sampleIndex, numSamples);
        end
    end

    metadata = struct;
    metadata.testOnly = true;
    metadata.scenario = scenario;
    metadata.pilotCount = pilotCount;
    metadata.samplesPerSnr = samplesPerSnr;
    metadata.snrValuesDb = snrValuesDb;
    metadata.channelParameters = struct( ...
        'carrierFrequencyHz',carrierFrequencyHz, ...
        'receiverSpeedKmh',receiverSpeedKmh, ...
        'maximumDopplerHz',maximumDopplerHz, ...
        'subcarrierSpacingHz',subcarrierSpacingHz, ...
        'sampleRateHz',sampleRateHz, ...
        'nSubcarriers',nSubcarriers, ...
        'nSymbols',nSymbols, ...
        'cyclicPrefixLengthSamples',cpLength, ...
        'modelType','GMEDS', ...
        'nTerms',16);
    metadata.pilotRowsMatlabOneBased = pilotRows;
    metadata.pilotColumnsMatlabOneBased = pilotColumns;
    metadata.baseSeed = baseSeed;
    metadata.assumptions = { ...
        'EPA2 and EPA4 use the first 2 and 4 standard EPA taps as custom profiles.', ...
    'The paper does not specify the EPA path-subset construction.'};
    metadata.arrayLayout = struct( ...
        'X_LS','[sample, real_imag, pilot_frequency, pilot_time]', ...
        'H_TRUE','[sample, real_imag, subcarrier, symbol]', ...
        'SNR_DB','[sample, 1]');
    SNR_DB = single(snrDbPerSample);

    outputFolder = fileparts(outputFile);
    if ~isempty(outputFolder) && ~exist(outputFolder, 'dir')
        mkdir(outputFolder);
    end
    save(outputFile, 'X_LS', 'H_TRUE', 'SNR_DB', 'metadata', '-v7.3');
    fprintf('Saved %s\n', outputFile);
end

function waveform = ofdmModulate(resourceGrid, nFft, cpLength)
    timeSymbols = ifft(resourceGrid, nFft, 1) * sqrt(nFft);
    withCp = [timeSymbols(end-cpLength+1:end,:); timeSymbols];
    waveform = withCp(:);
end

function resourceGrid = ofdmDemodulate(waveform, nFft, cpLength, nSymbols)
    symbolLength = nFft + cpLength;
    assert(numel(waveform) == nSymbols * symbolLength, ...
        'Unexpected waveform length after delay compensation.');
    withCp = reshape(waveform, symbolLength, nSymbols);
    timeSymbols = withCp(cpLength+1:end,:);
    resourceGrid = fft(timeSymbols, nFft, 1) / sqrt(nFft);
end
