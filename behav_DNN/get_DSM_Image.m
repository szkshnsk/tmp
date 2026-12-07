function dsm = get_DSM_Image(X)

dsm = squareform(pdist(X, 'euclidean'));

end