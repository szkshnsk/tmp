function z = fisher_z(r)
%FISHER_Z Numerically safe Fisher r-to-z transformation.

tol = eps('double');
r = min(max(r, -1 + tol), 1 - tol);
z = atanh(r);

end
