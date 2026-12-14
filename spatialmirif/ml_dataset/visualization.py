"""Dataset composition and split QC; no classifier metrics."""
def save_qc_figures(folder, section_summary, assignment, fold_summary, pixel_qc):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch
    def save(fig,name):
        fig.tight_layout()
        for ext in ('png','pdf'):
            fig.savefig(folder/f'{name}.{ext}',dpi=300,bbox_inches='tight')
        plt.close(fig)
    width = max(8,min(24,len(section_summary)*0.65))
    fig,ax=plt.subplots(figsize=(width,4.5))
    x=np.arange(len(section_summary)); p=section_summary.n_positive_patches; n=section_summary.n_negative_patches
    ax.bar(x,p,label='Positive patches');ax.bar(x,n,bottom=p,label='Candidate-negative patches')
    ax.set_xticks(x,section_summary.section_id,rotation=60,ha='right');ax.set_ylabel('Patch count');ax.legend(frameon=False)
    save(fig,'class_distribution')
    nfold=len(fold_summary); matrix=np.zeros((nfold,len(assignment)),dtype=int)
    for j,row in enumerate(assignment.itertuples()):
        if row.role=='independent_test': matrix[:,j]=2
        else: matrix[int(row.cv_fold)-1,j]=1
    fig,ax=plt.subplots(figsize=(width,max(3,0.5*nfold+1.5)))
    colors=['#39865c','#477cb3','#c68c35']
    ax.imshow(matrix,aspect='auto',cmap=ListedColormap(colors),vmin=0,vmax=2)
    ax.set_xticks(range(len(assignment)),assignment.section_id,rotation=60,ha='right')
    ax.set_yticks(range(nfold),[f'Fold {i+1}' for i in range(nfold)])
    ax.legend(handles=[Patch(color=c,label=l) for c,l in zip(colors,['Train','Validation','Independent test'])],loc='upper center',bbox_to_anchor=(0.5,1.18),ncol=3,frameon=False)
    save(fig,'section_split_overview')
    fig,ax=plt.subplots(figsize=(8,4));x=np.arange(nfold)
    ax.bar(x-.18,fold_summary.train_patches,.36,label='Training');ax.bar(x+.18,fold_summary.validation_patches,.36,label='Validation')
    ax.set_xticks(x,fold_summary.fold);ax.set(xlabel='Fold',ylabel='Patch count');ax.legend(frameon=False)
    save(fig,'fold_distribution')
    if pixel_qc is not None:
        fig,ax=plt.subplots(figsize=(width,4.5));x=np.arange(len(pixel_qc));p=pixel_qc.n_positive_pixels;n=pixel_qc.n_negative_pixels
        ax.bar(x,p,label='Plaque pixels');ax.bar(x,n,bottom=p,label='Eligible negative pixels')
        ax.set_xticks(x,pixel_qc.section_id,rotation=60,ha='right');ax.set_ylabel('Unique supervised pixels');ax.legend(frameon=False)
        save(fig,'pixel_supervision_distribution')
