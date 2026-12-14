import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
rng=np.random.default_rng(200)
H1=np.array([[1,1,0],[0,1,1],[1.5,0,1.]])
H2=np.array([[1,12/17,0],[0,1,17/22],[11/9,0,1.]])
B1,B2=np.linalg.inv(H1),np.linalg.inv(H2)
L1=np.eye(3); L2=np.diag(np.sqrt([12/17,17/22,22/27]))
u=np.array([1.,0,0]); b=(B1-B2)@u
for name,L in [('Matched',L2),('Different',L2@np.diag(np.sqrt([1.5,.7,1.2])))]:
    A1,A2=B1@L1,B2@L
    C1,C2=A1@A1.T,A2@A2.T
    U,s,Vt=np.linalg.svd(A2.T@A1); Q=U@Vt
    w=b@b+np.trace(C1)+np.trace(C2)-2*s.sum()
    print(name,'W2sq',w,'cov term',w-b@b,'noise cost',np.linalg.norm(L1-L,'fro')**2,'b2',b@b)
    for label,R in [('Independent',np.zeros((3,3))),('Noise-optimal',np.eye(3)),('Outcome-optimal',Q)]:
        # Z2 = L R G if R orthogonal, independent otherwise
        cost=np.trace(C1)+np.trace(C2)-2*np.trace(A1@R.T@A2.T)+b@b
        G=rng.normal(size=(200,1000,3))
        F=rng.normal(size=G.shape) if label=='Independent' else G@R.T
        diff=G@A1.T-F@A2.T+b
        est=np.mean(np.sum(diff**2,axis=-1),axis=1)
        print(label,*(f'{v:.6f}' for v in [cost,est.mean(),est.std(ddof=1)]))
    for n in [25,50,100,200,400]:
        vals=[]
        for _ in range(100):
            x=rng.normal(size=(n,3))@A1.T+B1@u
            y=rng.normal(size=(n,3))@A2.T+B2@u
            cost=cdist(x,y,'sqeuclidean'); i,j=linear_sum_assignment(cost)
            vals.append(cost[i,j].mean())
        v=np.array(vals)
        print(n,*(f'{x:.6f}' for x in [v.mean(),v.std(ddof=1),np.sqrt(np.mean((v-w)**2))]))
