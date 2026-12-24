class Solution {
public:
    void merge(vector<int>& nums1, int m, vector<int>& nums2, int n) {
        // nums1 = [1,2,3,0,0,0], m = 3, nums2 = [2,5,6], n = 3
        // i = pointer akhir bagian valid nums1, j = pointer akhir nums2,
        // k = posisi penulisan (paling belakang), mulai dari kanan
        int i = m - 1; // 2 (nilai 3)
        int j = n - 1; // 2 (nilai 6)
        int k = m + n - 1; // 5

        // berhenti saat nums2 habis. Sisa nums1 tidak perlu disalin
        // karena sudah berada di posisi yang benar.
        while (j >= 0) {
            // iterasi 1: i=2, j=2, k=5
            //   nums1[2]=3 > nums2[2]=6 ? tidak -> else
            //   nums1[5] = 6, j=1, k=4
            //   nums1 = [1,2,3,0,0,6]

            // iterasi 2: i=2, j=1, k=4
            //   nums1[2]=3 > nums2[1]=5 ? tidak -> else
            //   nums1[4] = 5, j=0, k=3
            //   nums1 = [1,2,3,0,5,6]

            // iterasi 3: i=2, j=0, k=3
            //   nums1[2]=3 > nums2[0]=2 ? ya -> if
            //   nums1[3] = 3, i=1, k=2
            //   nums1 = [1,2,3,3,5,6]

            // iterasi 4: i=1, j=0, k=2
            //   nums1[1]=2 > nums2[0]=2 ? tidak -> else
            //   nums1[2] = 2, j=-1, k=1
            //   nums1 = [1,2,2,3,5,6]

            // j = -1, loop berhenti
            if (i >= 0 && nums1[i] > nums2[j]) {
                // ambil dari nums1 (lebih besar), tulis di belakang
                nums1[k--] = nums1[i--];
            } else {
                // ambil dari nums2 (lebih besar atau sama, atau nums1 sudah habis)
                nums1[k--] = nums2[j--];
            }
        }
        // hasil akhir: nums1 = [1,2,2,3,5,6]
    }
};