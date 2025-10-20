S = 10; h = 0.6; M = 4;

%simple fixed data
ywv = [1 1 1 2 2 2]; ylv = [2 2 2 3 3 3];
T = length(ywv);

% % %random outcomes
% T = 200; rng("default");
% skill = [1 3 5 8]; combos = combo(M);
%
% skillevolve = 1; %0 for fixed skills, 1 for skill 1 evolving
% matchup = matchups(T,M);
% [ywv, ylv, play1skill] = matchupres(T, skill, obs, combos, Z, matchup, skillevolve,S,M);
% disp(play1skill)



%initialising the filtering distributions
P = pmatrix(S,h); O = somatrix(S);
filter = cell(1, T+1);
filter{1}(1:M, 1:S) = 1/S;

matchcount = 1;
for t = 2:T+1
    filter{t} = filter{t-1}*P; %updating the filtering distribution
    %pulling out the players who played at time t
    yw = ywv(t-1);
    yl = ylv(t-1);

    %updating only relevant players with the observation matrix
    play1filter = filter{t}(yw,:);
    play2filter = filter{t}(yl, :);
    predict_joint = play1filter'*play2filter;
    filter_joint = predict_joint.*O;
    filter_joint = filter_joint/sum(filter_joint, "all");

    %marginalising to recover individual skills
    newskills1 = zeros(1,S);
    newskills2 = zeros(1,S);
    for i = 1:S
        newskills1(i) = sum(filter_joint(i,:));
        newskills2(i) = sum(filter_joint(:,i));
    end

    filter{t}(yw, :) = newskills1;
    filter{t}(yl,:) = newskills2;

end
%plotting

%plotting bar graphs
figure
hold on
if T > 10
    nplots = 11;
else
    nplots = T+1;
end

for t = 1:(nplots)
    for m = 1:M
        subplot(nplots, M, (t-1)*M+m)
        bar(filter{t}(m,:))
        ylim([0 1.5*max(filter{t}(m,:))])
        title(sprintf('t=%d, Player %d', t-1, m))
    end
end
sgtitle(sprintf("The decoupling approximation for simple data"));
hold off

%calculating the expected skills
expectedskill = zeros(M,T+1);
for m = 1:M
    for t = 1:T+1
        expectedskill(m,t) = filter{t}(m,:)*skilllevels';
    end
end

%plotting the expected skills over time
figure
xlim([0 1.05*T]); ylim([1 S]);
hold on
for m = 1:M
    plot(expectedskill(m,:));
end
xlabel("time"); ylabel("player skill level"); legend("Player 1", "Player 2", "Player 3", "Player 4");
title("Expected skill of players with skill variability found using the decoupling model")
hold off

%small observation matrix
function obs_s = somatrix(S)
obs_s = zeros(S);
for i = 1:S
    for j = 1:S
        x = i-j;
        obs_s(i,j) = 1/(1+exp(-x));
    end
end
end

%random walk matrix
function P = pmatrix(S,h)
P = diag(ones(1,S)*(1-h)) + diag([h (ones(1,S-2)*h/2)],1) + diag([(ones(1,S-2)*h/2) h],-1);
end

%finding the relaving entry of the observation matrix for the match result
%generation
function omatrixprob = omatrixprob(skill, matchups, t, omatrix, combos, Z)
target = [matchups(t,1) matchups(t,2)];
col = find(ismember(combos, target, 'rows'));
row = find(ismember(Z, skill, 'rows'));
omatrixprob = omatrix(row, col);
end


%deciding the outcome of the match based on the random pairings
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
