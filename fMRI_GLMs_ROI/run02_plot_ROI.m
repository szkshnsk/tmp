function run02_plot_ROI
%%
clear all; close all; clc;

% 基本情報
subs_list = {'001','002','003','004','005','006','007','008','009','010','011','012','013','014','015','016','017','018','019','020','021','022','023','024','025','026','027','028','029','030','031'}; % 被験者リスト
model_name_list = {'glm_000'};
con_name_list = {
    %{'ImagexValue_1','ImagexValue_2','ImagexValue_3'}
    {'ImagexValue'}
    };

% ROI情報
roi_names = {'VMPFC_CR','VS_L_CR','VS_R_CR'};
roi_size = 8;
%ylim_data = {[0,0.012],[0,5]};
%ytic_data = {[0,0.005,0.01],[0,2,4]};


for m = 1:length(model_name_list)

    model_name = model_name_list{m};
    con_name_list_tmp = con_name_list{m};

    for c = 1:length(con_name_list_tmp)
        
        con_name = con_name_list_tmp{c}; % コントラスト名の指定
        disp(con_name)

        for r = 1:length(roi_names)

            disp(roi_names{r})
            
            for s = roi_size

                data_store_beta = [];
                for i = 1:length(subs_list)

                    %disp(subs_list{i})

                    % 結果の読み出し
                    fname_load = ['roi_results/sub',subs_list{i},'_',model_name,'_',con_name,'_',roi_names{r},'_',num2str(s),'.mat'];
                    % disp(fname_load);
                    load(fname_load,'beta');
                    data_store_beta = [data_store_beta; beta];

                end

                [h,p,ci,stats] = ttest(data_store_beta);
                %mean(data_store_beta)/std(data_store_beta)
                disp(stats)
                disp(p)

                figure(m)
                data_m = mean(data_store_beta);
                data_e = std(data_store_beta)/sqrt(size(data_store_beta,1));
                hold on
                bar(r,data_m,'EdgeColor',[1 0.5 0],'FaceColor',[1 0.5 0])
                plot(r * ones(length(data_store_beta),1) + 0.2*(rand(length(data_store_beta),1) - 0.5), data_store_beta,...
                    'o','MarkerSize',9,'MarkerFaceColor',[0.75,0.75,0.75],'MarkerEdgeColor',[0.75,0.75,0.75])
                errorbar(r,data_m,data_e,'k.','LineWidth',1)
                hold off
                xlim([0.4 3.6])
                ylim([-3,6])
                set(gca,'YTick',[-2,0,2,4,6])
                set(gca,'XTickLabel',{})

            end

        end
    end
end

end