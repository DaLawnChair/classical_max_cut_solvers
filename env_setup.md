For usage of the BM and SDP solver:
`git clone https://github.com/pandrey-fr/maxcut.git`
`cd maxcut`


Note: this package will return the maxcut value as the mean rather than the average.
Update 
def get_cut_value(graph, partition):
    # ... 
    # return in_cut / total
    return in_cut

Once change, download the folder
`pip install .`