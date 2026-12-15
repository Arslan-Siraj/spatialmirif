"""Final dataset composition and split QC; no classifier metrics or spectral changes."""


def save_qc_figures(folder, section_summary, assignment, fold_summary, pixel_qc,
                    example_patches=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.colors import ListedColormap, BoundaryNorm
    from matplotlib.patches import Patch

    green, blue, gold, gray = '#238653', '#4076a6', '#ce9435', '#b5b5b5'
    folder.mkdir(parents=True, exist_ok=True)
    width = max(8, len(section_summary) * 0.9)

    def save(fig, name, directory=folder):
        try:
            for ext in ('png', 'pdf'):
                fig.savefig(directory / f'{name}.{ext}', dpi=300, bbox_inches='tight', facecolor='white')
        finally:
            plt.close(fig)

    def grouped(ax, x, a, b, names, colors=(green, blue)):
        a, b = np.asarray(a), np.asarray(b)
        bars = [ax.bar(x-.19, a, .36, label=names[0], color=colors[0]),
                ax.bar(x+.19, b, .36, label=names[1], color=colors[1])]
        maximum = max(1, float(a.max()), float(b.max()))
        ax.set_ylim(0, maximum*1.28)
        for group in bars:
            ax.bar_label(group, labels=[f'{int(r.get_height()):,}' for r in group],
                         padding=3, rotation=90, fontsize=9)
        ax.spines[['top', 'right']].set_visible(False)
        ax.legend(frameon=False, loc='lower center', bbox_to_anchor=(.5, 1.01), ncol=2)
        return maximum

    def section_ticks(ax, names):
        ax.set_xticks(np.arange(len(names)), names, rotation=45, ha='right')

    # Retain established filenames for compatibility with the workflow README and tests.
    fig, ax = plt.subplots(figsize=(width, 5), layout='constrained')
    x = np.arange(len(section_summary))
    grouped(ax, x, section_summary.n_positive_patches, section_summary.n_negative_patches,
            ('Positive patches', 'Candidate-negative patches'))
    section_ticks(ax, section_summary.section_id)
    ax.set_ylabel('Final patch count')
    fig.suptitle('Final positive and candidate-negative patches by section')
    save(fig, 'class_distribution')

    nfold = len(fold_summary)
    matrix = np.zeros((nfold, len(assignment)), dtype=int)
    for j, row in enumerate(assignment.itertuples()):
        if row.role == 'independent_test':
            matrix[:, j] = 2
        else:
            matrix[int(row.cv_fold)-1, j] = 1
    fig, ax = plt.subplots(figsize=(width, max(3.2, .55*nfold+1.8)), layout='constrained')
    ax.imshow(matrix, aspect='auto', cmap=ListedColormap([green, blue, gold]), vmin=0, vmax=2)
    section_ticks(ax, assignment.section_id)
    ax.set_yticks(range(nfold), [f'Fold {f}' for f in fold_summary.fold])
    for i in range(nfold):
        for j in range(len(assignment)):
            ax.text(j, i, ('Tr','Val','Test')[matrix[i,j]], ha='center', va='center', color='white', fontsize=9)
    ax.legend(handles=[Patch(color=c, label=l) for c,l in zip([green,blue,gold], ['Training','Validation','Independent test'])],
              loc='lower center', bbox_to_anchor=(.5,1.01), ncol=3, frameon=False)
    fig.suptitle('Frozen cross-validation and independent test assignments')
    save(fig, 'section_split_overview')

    # Counts come from the actual section totals, not the assignment-only table.
    test_ids = assignment.loc[assignment.role.eq('independent_test'), 'section_id']
    independent_test = int(section_summary.loc[section_summary.section_id.isin(test_ids), 'n_patches'].sum())
    fig, ax = plt.subplots(figsize=(max(8, nfold*1.1),5), layout='constrained')
    x = np.arange(nfold)
    maximum = grouped(ax, x, fold_summary.train_patches, fold_summary.validation_patches, ('Training','Validation'))
    ax.set_ylim(0, max(maximum, independent_test)*1.28)
    ax.axhline(independent_test, color=gold, linestyle='--', linewidth=1.5,
               label=f'Independent test (fixed): {independent_test:,}')
    ax.legend(frameon=False, loc='lower center', bbox_to_anchor=(.5,1.01), ncol=3)
    ax.set_xticks(x, fold_summary.fold)
    ax.set(xlabel='Fold', ylabel='Patches')
    fig.suptitle('Sample counts by fold')
    save(fig, 'fold_distribution')

    if pixel_qc is not None:
        # Show all patch pixel occurrences, including repeated physical coordinates.
        fig, ax = plt.subplots(figsize=(width,5.5),layout='constrained')
        x = np.arange(len(pixel_qc))
        series = [('n_positive_pixels','Accepted plaque pixels',green),
                  ('n_negative_pixels','Candidate-negative pixels',blue),
                  ('n_ignored_patch_pixels','Ignored surrounding pixels',gray)]
        maximum = max(1, max(float(pixel_qc[key].max()) for key,_,_ in series))
        ax.set_ylim(0,maximum*1.35)
        for i,(key,label,color) in enumerate(series):
            bars=ax.bar(x+(i-1)*.25,pixel_qc[key],.24,label=label,color=color)
            ax.bar_label(bars,labels=[f'{int(v):,}' for v in pixel_qc[key]],padding=3,rotation=90,fontsize=9)
        section_ticks(ax,pixel_qc.section_id)
        ax.spines[['top','right']].set_visible(False)
        ax.set_ylabel('Pixel occurrences')
        ax.legend(frameon=False,loc='lower center',bbox_to_anchor=(.5,1.01),ncol=3,fontsize=9)
        fig.suptitle('Final pixel-label distribution by section')
        save(fig,'pixel_supervision_distribution')

    if example_patches is not None:
        labels_cmap = ListedColormap([gray,blue,green])
        labels_norm = BoundaryNorm([-1.5,-.5,.5,1.5],3)
        for examples in example_patches:
            sid = examples['section_id']
            directory = folder/'patch_label_examples'
            directory.mkdir(exist_ok=True)
            fig, axes = plt.subplots(2,2,figsize=(8,8),layout='constrained')
            for i, name in enumerate(('positive','negative')):
                image, mask = examples.get(f'{name}_image'), examples.get(f'{name}_labels')
                ax, bx = axes[i]
                if image is None:
                    ax.axis('off'); bx.axis('off')
                    ax.text(.5,.5,f'No {name} patches',transform=ax.transAxes,ha='center')
                    continue
                im = ax.imshow(image,cmap='viridis',interpolation='nearest')
                fig.colorbar(im,ax=ax,shrink=.8)
                ax.set_title(f"{examples['representation']} | {name}\n{examples['band_cm1']:.1f} cm⁻¹")
                bx.imshow(mask,cmap=labels_cmap,norm=labels_norm,interpolation='nearest')
                bx.set_title('Pixel labels')
                for a in (ax,bx): a.set(xlabel='x',ylabel='y')
                ax.set_xlabel(f"x\n{examples[name+'_patch_id']}",fontsize=9)
            fig.suptitle(f'{sid} — patch and pixel-label examples')
            handles = [Patch(color=c,label=t) for c,t in zip([gray,blue,green],['−1: ignore','0: candidate-negative','1: accepted plaque'])]
            # Place the legend above the image panels, inside the saved figure.
            axes[0,1].legend(handles=handles,loc='lower center',bbox_to_anchor=(.05,1.23),ncol=3,frameon=False,fontsize=9)
            save(fig,sid,directory)
