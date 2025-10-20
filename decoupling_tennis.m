S = 50; h = 0.6;
%getting the tennis match results
results_tab = readtable("tennis_matches.csv");
results = table2array(results_tab(:,2:3));
totaldays = table2array(max(results_tab(:,1)));
M = table2array(max(results_tab(:,2)));
matchesperday = zeros(totaldays,1);
for i = 1:totaldays
    matchesperday(i) = table2array(sum(results_tab(:, 1) == i));
end
T = totaldays;

%initialising the filtering distributions
P = pmatrix(S,h); O = somatrix(S);
filter = cell(1, T+1);
filter{1}(1:M, 1:S) = 1/S;

%calculating filtering distributions
matchcount = 1;
for t = 2:T+1
    filter{t} = filter{t-1}*P; %updating based only on the random walk

    for m = 1:matchesperday(t-1) %iterating across all matches on day t
        %retrieving the winner and loser of the match and getting their
        %individual filters
        yw = results(matchcount, 1);
        yl = results(matchcount, 2);
        play1filter = filter{t}(yw,:);
        play2filter = filter{t}(yl, :);

        %getting the joint prediction distribution and updating
        predict_joint = play1filter'*play2filter;
        filter_joint = predict_joint.*O;
        filter_joint = filter_joint/sum(filter_joint, "all");

        %marginalising to recover the inidivudal filters
        newskills1 = zeros(1,S);
        newskills2 = zeros(1,S);
        for i = 1:S
            newskills1(i) = sum(filter_joint(i,:));
            newskills2(i) = sum(filter_joint(:,i));
        end

        filter{t}(yw, :) = newskills1;
        filter{t}(yl,:) = newskills2;

        matchcount = matchcount + 1;
    end
end

%finding expected skill level
skilllevels = 1:S;
expectedskill = zeros(M,T+1);
for m = 1:M
    for t = 1:T+1
        expectedskill(m,t) = filter{t}(m,:)*skilllevels';
    end
end


%choosing which players to plot


nplay = 10; %the number of players to consider

% %players with most matches
% [numbplayed, numbplayedplayer] = groupcounts([results(:,1); results(:,2)]);
% [players, maxplayindx] = maxk(numbplayed,nplay);
% for i = 1:nplay
% playersindx(i) = numbplayedplayer(maxplayindx(i));
% end

%players with the least matches
[numbplayed, numbplayedplayer] = groupcounts([results(:,1); results(:,2)]);
[players, maxplayindx] = mink(numbplayed,nplay);
for i = 1:nplay
playersindx(i) = numbplayedplayer(maxplayindx(i));
end

%finding the names of relevant players
playernames = readtable("tennis_players.csv");
for i = 1:nplay
play = table2array(playernames(:,1) == playersindx(i));
playername(i) = table2array(playernames(play,2));
end

%PLOTTING

%plotting the expectd skill over time
figure
xlim([0 1.05*T]); ylim([1 S]);
hold on
for m = 1:nplay
    player = playersindx(m);
    name = string(playername(m));
    plot(expectedskill(player,:), 'DisplayName', name);
end
title("The skill evolution of the players who played the most games")
xlabel("time"); ylabel("player skill")
legend('show')     
legend('Location', 'eastoutside')
hold off

% %skill for an individual player
% figure
% xlim([0 1.05*T]); ylim([30 S]);
% hold on
% plot(expectedskill(38,:));
% legend("Ash Barty")
% xlabel("time"); ylabel("player skill")
% title("The skill evolution of Ash Barty over time");
% hold off


function obs_s = somatrix(S)
obs_s = zeros(S);
for i = 1:S
    for j = 1:S
        x = i-j;
        obs_s(i,j) = 1/(1+exp(-x));
    end
end
end

function P = pmatrix(S,h)
P = diag(ones(1,S)*(1-h)) + diag([h (ones(1,S-2)*h/2)],1) + diag([(ones(1,S-2)*h/2) h],-1);
end
