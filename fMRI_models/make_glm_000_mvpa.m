function make_glm_000_mvpa
%%
clear all; close all; clc;
glm_name = 'glm_000_mvpa'; % モデルの名前
subs_list = {'001','002','003','004','005','006','007','008','009','010','011','012','013','014','015','016','017','018','019','020','021','022','023','024','025','026','027','028','029','030','031'}; % 被験者リスト
runs_tmp = {'1','2','3','4','5','6','7','8','9','10','11','12'}; % Runの数

for s = 1:length(subs_list)
    
    subs = subs_list{s};
    disp(['********** ',subs, ' **********'])

    %%%%% ディレクトリの作成 %%%%%
    dir_save = ['/Volumes/mri_suzuki7/FOOD_MRI/derivatives/sub-',subs,'/glm_model/',glm_name]; disp(dir_save)
    if ~exist(dir_save ,'dir'), mkdir(dir_save); end

    %%%%% 一部の欠損データを処理 %%%%%
    if isequal(subs,'016')
        runs = {'1','2','3','4','5','6','7','8','9','10'};
    else
        runs = runs_tmp;
    end
    
    %%%%% 各セッションのデザイン作成 %%%%%
    for i = 1:length(runs)

        disp(['********** run ',runs{i}, ' **********'])
        
        % 行動データの読み込み
        file_tmp = ['/Users/shinsuke/Library/CloudStorage/Dropbox/p24_FoodMRI/data_behav/sub_',subs,'/sub_',subs,'_run_',runs{i},'.csv']; disp(file_tmp)
        data_tmp = readtable(file_tmp);
        
        %%%%% 各条件のデータ整理

        % Question
        names{1} = 'Question';
        onsets{1} = data_tmp.question;
        durations{1} = data_tmp.rating - data_tmp.question;

        % Index for NO-MISS trials
        idx_nomiss = ~(data_tmp.RatingValue == 0);

        % Response
        names{2} = 'Response';
        onsets{2} = data_tmp.rating(idx_nomiss);
        durations{2} = 0;

        % Feedback
        names{3} = 'Feedback';
        onsets{3} = data_tmp.rating(idx_nomiss);
        durations{3} = 0.5;

        % Image:
        num_trials = length(data_tmp.question);
        for t = 1:num_trials
            names{t + 3} = ['Image_',num2str(t)];
            onsets{t + 3} = data_tmp.image(t);
            durations{t + 3} = data_tmp.question(t) - data_tmp.image(t);
        end

        % Save
        f_name_save = [dir_save,'/',glm_name,'_',runs{i}];
        save(f_name_save,'names','onsets','durations')
        
        clear names onsets durations;
        
    end
    
end
