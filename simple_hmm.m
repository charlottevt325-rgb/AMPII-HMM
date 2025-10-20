close all;
S = 10; M = 4; h = 0.6;

%%initialising values
Z = zmatrix(S,M); P = pmatrix(S,h); p0 = 1/S^M; combos = combo(M); obs = omatrix(M,Z,combos);
Pbig = pbmatrix(S,M,Z,P);

% POSSIBLE MATCH OUTCOMES
% fixed outcomes
yw = [1 1 1 2 2 2]; yl = [2 2 2 3 3 3];
T = length(yw);


% %random outcomes
% T = 200; rng("default");
% skill = [1 3 5 8];
% skillevolve = 1; %0 for fixed skills, 1 for skill 1 evolving
% matchup = matchups(T,M);
% [yw, yl, play1skill] = matchupres(T, skill, obs, combos, Z, matchup, skillevolve,S,M);


%FORWARD ALGORITHM
alpha = zeros(T+1, S^M);
alpha(1, :) = p0;

%step 1
alpha(2,:) = p0.*omatrixcol(combos, yw, yl, 1, obs)';
total = sum(alpha(2,:));
alpha(2,:) = alpha(2,:)/total;

for t = 3:T+1
    %evolve forward
    alpha(t,:) = alpha(t-1,:)*Pbig;
    alpha(t,:) = alpha(t, :).*omatrixcol(combos, yw, yl, t-1, obs)';
    %disp(observp(yw, yl, t-1, M, Z));
    total = sum(alpha(t, :));
    alpha(t,:) = alpha(t, :)/total;
end

%marginals
marg = cell(1,T+1);
for t = 1:(T+1)
    marg{t} = marginal(S, M, alpha, t, Z);
end


%expected skill level
skilllevels = 1:S;
expectedskill = zeros(M,T+1);
for m = 1:M
    for t = 1:T+1
        expectedskill(m,t) = marg{t}(m,:)*skilllevels';
    end
end

% Plotting

%plotting the bar graphs
figure
hold on
if T > 10
    nplots = 11;
else
    nplots = T;
end
for t = 1:(nplots)
    for m = 1:M
        subplot(nplots, M, (t-1)*M+m)
        bar(marg{t}(m,:))
        ylim([0 1.5*max(marg{t}(m,:))])
        title(sprintf('t=%d, Player %d', t-1, m))
    end
end
sgtitle(sprintf("The filtering distributions of each player for time steps 0 to %d, with h = %.1f", T, h));
hold off

%plotting expected value over time
figure
xlim([0 1.05*T]); ylim([1 S]);
hold on
for m = 1:M
    plot(expectedskill(m,:));
end
xlabel("time"); ylabel("player skill level"); legend("Player 1", "Player 2", "Player 3", "Player 4");
title(sprintf("The evolution of expected player skills over time with Player 1 improving, players 2 - 4 fixed"))
hold off

%plotting the true skill of player 1 compared to the expected skill when
%the skill is evolving
if skillevolve == 1
figure
xlim([0 1.05*T]); ylim([1 S]);
hold on
plot(expectedskill(1,:));
plot(play1skill);
xlabel("time"); ylabel("player skill level"); legend("Player 1 Expected Skill", "Player 1 True Skill");
title("Comparing the expected and true skills of player 1 over time");
hold off
end

%FUNCTIONS
%inidividual skill transition matrix
function P = pmatrix(S,h)
P = diag(ones(1,S)*(1-h)) + diag([h (ones(1,S-2)*h/2)],1) + diag([(ones(1,S-2)*h/2) h],-1);
end

%skill-tuple transition matrix
function P_big = pbmatrix(S,M,Z,P)
P_big = ones(S^M, S^M);
for row = 1:S^M
    for col = 1:S^M
        from = Z(row, :);
        to = Z(col,:);
        for m = 1:M
            P_big(row, col) = P_big(row,col)*P(from(m),to(m));
        end
    end
end
end

%z matrix
function Z = zmatrix(S,M)
Z = zeros(S^M, M);
idx = 1;
for i = 0:(S^M - 1)
    state = zeros(1, M);
    for m = M:-1:1
        state(m) = mod(i, S) + 1;
        i = floor(i / S);
    end
    Z(idx, :) = state;
    idx = idx + 1;
end
end


%combinations of skill players
function combos = combo(M)
combos = zeros(M*(M-1), 2);
index = 1;
for i = 1:M
    for j = 1:M
        if i ~= j
            combos(index, :) = [i j];
            index = index + 1;
        end
    end
end
end

%large observation matrix
function omatrix = omatrix(M, Z, combos)
omatrix = zeros(size(Z,1),M*(M-1));
for i = 1:size(Z,1)
    for j = 1:M*(M-1)
        win = combos(j,1);
        loss = combos(j,2);
        x = (Z(i,win) - Z(i, loss));
        omatrix(i,j) = 2/(M*(M-1))*1/(1+exp(-x));

    end
end
end

%calculating marginals
function marg = marginal(S,M, alpha,t,Z)
marg = zeros(M, S);
for m = 1:M
    for s = 1:S
        marg(m,s) = sum(alpha(t,:).*(Z(:,m) == s)');
    end
end
end

%finding the relevant column of the observation matrix for the forward
%function
function omatrixcol = omatrixcol(combos, yw, yl, t, omatrix)
target = [yw(t) yl(t)];
col = find(ismember(combos, target, 'rows'));
omatrixcol = omatrix(:,col);
end

%finding the relaving entry of the observation matrix for the match result
%generation
function omatrixprob = omatrixprob(skill, matchups, t, omatrix, combos, Z)
target = [matchups(t,1) matchups(t,2)];
col = find(ismember(combos, target, 'rows'));
row = find(ismember(Z, skill, 'rows'));
omatrixprob = omatrix(row, col);
end


%randomly generate t matches between 2 players
function matchups = matchups(T,M)
matchups = zeros(T, 2);
for t = 1:T
    matchups(t,1) = randi(M);
    while(matchups(t,2) == 0 || matchups(t,2) == matchups(t,1))
        matchups(t,2) = randi(M);
    end
end
end

%determining the winners and loses of matchups based on the skill level
function [yw, yl, play1skill] = matchupres(T, skill, obs, combos, Z, matchups, skillevolve,S,M)
yw = zeros(1,T); yl = zeros(1,T);  play1skill = zeros(1,T+1);
for t = 1:T
    play1skill(1) = 1;
    if skillevolve == 1
        update = normrnd(0,1);
        if skill(1) < S  && update > 1.5
            skill(1) = skill(1) + 1;
        end
    end
    play1skill(t+1) = skill(1);

    prob = M*(M-1)/2*omatrixprob(skill, matchups, t, obs, combos, Z);
    r = normrnd(0.5,0.20);
    if prob > r
        yw(t) = matchups(t,1);
        yl(t) = matchups(t,2);
    else
        yw(t) = matchups(t,2);
        yl(t) = matchups(t,1);
    end
end
end