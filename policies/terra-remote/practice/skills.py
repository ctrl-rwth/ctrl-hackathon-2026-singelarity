import remote

def solve(a,b):
    a=[row[:] + [v] for row,v in zip(a,b)]
    for i in range(len(b)):
        k=max(range(i,len(b)),key=lambda k:abs(a[k][i])); a[i],a[k]=a[k],a[i]
        d=a[i][i]
        for j in range(i,len(b)+1): a[i][j]/=d
        for k in range(len(b)):
            if k!=i:
                d=a[k][i]
                for j in range(i,len(b)+1): a[k][j]-=d*a[i][j]
    return [row[-1] for row in a]

def cart_delta(delta, damping=.08):
    s=remote.observe()['state']; out=[]
    for side in range(2):
        j=s['jac_xyz'][side]; d=delta[side]
        a=[[sum(j[r][k]*j[c][k] for k in range(7))+(damping*damping if r==c else 0) for c in range(3)] for r in range(3)]
        v=solve(a,d)
        out.extend([s['q'][side][k]+max(-.18,min(.18,sum(j[r][k]*v[r] for r in range(3)))) for k in range(7)])
    return out

def move_cart(delta,note):
    return remote.move([cart_delta(delta)],note)

def joint_delta(changes,note):
    s=remote.observe()['state']; q=sum(s['q'],[])
    for i,d in changes.items(): q[i]+=d
    return remote.move([q],note)
