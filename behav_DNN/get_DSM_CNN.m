function dsm = get_DSM_CNN(X)
%GET_DSM_CNN Correlation-distance DSM from images-by-features data.

dsm = 1 - corr(X');

end
